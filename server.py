import os, sys
from typing import List
from mcp.server import Server
from mcp.types import Tool, TextContent, ListToolsResult, INVALID_PARAMS
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError, ErrorData
from langchain_community.tools import YouTubeSearchTool
from langchain_community.document_loaders import YoutubeLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import lancedb
import asyncio
from dotenv import load_dotenv
import logging
from datetime import datetime

DATA_DIR = "./data"


# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)

# Silence noisy third-party loggers
for logger_name in ["asyncio", "urllib3.connectionpool", "mcp.server.lowlevel.server"]:
    logging.getLogger(logger_name).setLevel(logging.WARNING)

# Get current date for log filename
log_filename = datetime.now().strftime('%d-%m-%y') + '.log'
log_filepath = os.path.join(DATA_DIR, log_filename)

# Configure our application logger with proper formatting
logger = logging.getLogger("youtube-mcp")
logger.setLevel(logging.DEBUG)  # Set our logger to DEBUG level
logger.propagate = False  # Prevent double logging

# Create a formatter with proper newlines
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Create and add console handler
console_handler = logging.StreamHandler(sys.stderr)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Create and add file handler for logging to file
file_handler = logging.FileHandler(log_filepath)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

load_dotenv()

async def serve(read, write, options):
    """Run the YouTube MCP server."""
    logger.info("Initializing YouTube MCP Server")
    server = Server(name="youtube-mcp-server")
    logger.debug("Created MCP Server instance")
    
    youtube_search = YouTubeSearchTool()
    logger.debug("Initialized YouTube Search Tool")
    
    # helper: discover a supported Google GenAI embedding model
    def discover_supported_embedding_model(api_key: str):
        try:
            import httpx
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
            r = httpx.get(url, timeout=15)
            r.raise_for_status()
            data = r.json()
            models = data.get('models') or data.get('model') or []
            for m in models:
                name = m.get('name') or m.get('model') or m.get('id') or ''
                if not name:
                    continue
                if 'embed' in name.lower() or 'embedding' in name.lower():
                    return name
                for key in ('supportedMethods', 'features', 'capabilities'):
                    val = m.get(key)
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, str) and 'embed' in item.lower():
                                return name
            # fallback candidates
            candidates = ['textembedding-gecko-001', 'textembedding-gecko', 'models/textembedding-gecko-001', 'models/textembedding-gecko', 'models/embedding-001']
            for c in candidates:
                for m in models:
                    if c.lower() in (m.get('name','').lower()):
                        return m.get('name')
        except Exception:
            return None

    # helper: deterministic down-sample to target_dim
    def downsample_vector(vec, target_dim=768):
        n = len(vec)
        if n == target_dim:
            return list(float(x) for x in vec)
        if n % target_dim == 0:
            block = n // target_dim
            out = []
            for i in range(target_dim):
                start = i * block
                s = 0.0
                for j in range(start, start + block):
                    s += float(vec[j])
                out.append(s / block)
            return out
        out = []
        for i in range(target_dim):
            idx = int(i * n / target_dim)
            out.append(float(vec[min(idx, n - 1)]))
        return out
    
    db = lancedb.connect('youtube_db')
    logger.debug("Connected to LanceDB database")
    
    # Create videos table if it doesn't exist
    try:
        videos_table = db.open_table("videos")
        logger.debug("Opened existing videos table")
    except:
        import pyarrow as pa
        videos_table = db.create_table(
            "videos",
            schema=pa.schema([
                pa.field("id", pa.string(), nullable=False),
                pa.field("text", pa.string()),
                pa.field("metadata", pa.struct([]), nullable=True),  # JSON field as struct
                pa.field("vector", pa.list_(pa.float32(), 768))  # Fixed-size list for vector
            ]),
            mode="create"
        )
        logger.debug("Created new videos table")
    
    def clean_text(text: str) -> str:
        """Clean text to remove problematic characters."""
        try:
            # Replace emojis and special characters with their text equivalents
            # or remove them if no good replacement exists
            return text.encode('ascii', 'ignore').decode('ascii')
        except Exception:
            return str(text)

    async def fetch_transcript_with_timeout(video_url: str, timeout: int = 30) -> str:
        """Try multiple transcript retrieval methods with a timeout and fallbacks."""
        from urllib.parse import urlparse, parse_qs
        import asyncio

        def extract_video_id(url: str) -> str:
            parsed = urlparse(url)
            query = parse_qs(parsed.query)
            if 'v' in query:
                return query['v'][0]
            return parsed.path.split('/')[-1]

        video_id = extract_video_id(video_url)

        async def try_youtubeloader():
            try:
                def load_sync():
                    loader = YoutubeLoader.from_youtube_url(
                        youtube_url=video_url,
                        language=['en'],
                        add_video_info=False,
                        continue_on_failure=True,
                    )
                    docs = loader.load()
                    return docs

                docs = await asyncio.to_thread(load_sync)
                if docs:
                    return docs[0].page_content
                raise RuntimeError('YoutubeLoader returned no documents')
            except Exception as e:
                logger.debug('YoutubeLoader failed: %s', e)
                raise

        async def try_youtube_transcript_api():
            try:
                def fetch_sync():
                    from youtube_transcript_api import YouTubeTranscriptApi

                    ytt = YouTubeTranscriptApi()
                    # new API: list -> find_transcript -> fetch
                    transcript_list = ytt.list(video_id)
                    try:
                        transcript = transcript_list.find_transcript(['en'])
                    except Exception:
                        transcript = transcript_list.find_transcript(['en'])
                    fetched = transcript.fetch()
                    # fetched may be object with .snippets or list of dicts
                    if hasattr(fetched, 'snippets'):
                        pieces = [s.text for s in fetched.snippets]
                        return ' '.join(pieces)
                    else:
                        return ' '.join([p.get('text', '') for p in fetched])

                return await asyncio.to_thread(fetch_sync)
            except Exception as e:
                logger.debug('youtube_transcript_api failed: %s', e)
                raise

        async def try_youtubetranscript_site():
            try:
                import requests
                r = await asyncio.to_thread(lambda: requests.get(f'https://youtubetranscript.com/?server_vid={video_id}', headers={'User-Agent':'Mozilla/5.0'}, timeout=15))
                if r.status_code == 200 and '<transcript' in r.text:
                    # very small parser: extract text elements
                    from xml.etree import ElementTree as ET
                    root = ET.fromstring(r.text)
                    texts = [t.text for t in root.findall('.//text') if t.text]
                    return ' '.join(texts)
                raise RuntimeError('youtubetranscript site returned no transcript')
            except Exception as e:
                logger.debug('youtubetranscript.com fallback failed: %s', e)
                raise

        # Try methods in order with overall timeout: prefer direct API, then loader, then external site
        try:
            return await asyncio.wait_for(try_youtube_transcript_api(), timeout=timeout)
        except Exception:
            logger.info('youtube_transcript_api attempt failed or timed out, trying YoutubeLoader')

        try:
            return await asyncio.wait_for(try_youtubeloader(), timeout=timeout)
        except Exception:
            logger.info('YoutubeLoader attempt failed or timed out, trying external site')

        try:
            return await asyncio.wait_for(try_youtubetranscript_site(), timeout=timeout)
        except Exception as e:
            logger.error('All transcript methods failed: %s', e, exc_info=True)
            raise

    # Register the list_tools handler
    @server.list_tools()
    async def list_tools() -> List[Tool]:
        """Handle listing available tools"""
        logger.info("Handling list_tools request")
        tools = [
            Tool(
                name="search-youtube",
                description="Search for YouTube videos based on a query",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query string"},
                        "max_results": {"type": "integer", "description": "Maximum number of results to return", "default": 5}
                    },
                    "required": ["query"]
                }
            ),
            Tool(
                name="get-transcript",
                description="Get the transcript of a YouTube video",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "video_url": {"type": "string", "description": "URL of the YouTube video"}
                    },
                    "required": ["video_url"]
                }
            ),
            Tool(
                name="store-video-info",
                description="Store video information and transcript in the vector database",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "video_url": {"type": "string", "description": "URL of the YouTube video"},
                        "metadata": {"type": "object", "description": "Optional metadata about the video"}
                    },
                    "required": ["video_url"]
                }
            ),
            Tool(
                name="search-transcripts",
                description="Search stored video transcripts using semantic search",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "description": "Maximum number of results to return", "default": 3}
                    },
                    "required": ["query"]
                }
            )
        ]
        logger.debug(f"Returning {len(tools)} tools: {[tool.name for tool in tools]}")
        return tools

    # Register the call_tool handler
    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        try:
            logger.info(f"Handling tool call: {name} with arguments: {arguments}")

            if name == "search-youtube":
                max_results = int(arguments.get("max_results", 5))
                results = youtube_search.run(f"{arguments['query']},{max_results}")
                # Properly parse and clean results
                parsed_results = eval(results)  # Consider using json.loads() if results are JSON
                cleaned_results = clean_text(str(parsed_results))
                return [TextContent(type="text", text=cleaned_results)]
            
            elif name == "get-transcript":
                video_url = arguments.get("video_url")
                if not video_url:
                    return [TextContent(type="text", text="video_url is required")]
                try:
                    transcript_text = await fetch_transcript_with_timeout(video_url, timeout=30)
                    cleaned_transcript = clean_text(transcript_text)
                    return [TextContent(type="text", text=cleaned_transcript)]
                except Exception as e:
                    logger.error("Transcript retrieval failed for %s: %s", video_url, e, exc_info=True)
                    # Return a clear message instead of crashing the server
                    return [TextContent(type="text", text=f"Transcript retrieval failed: {e}")]
            
            elif name == "store-video-info":
                # Extract video_id from URL, handling URLs with additional parameters
                video_url = arguments["video_url"] if len(arguments["video_url"].split("&")) == 1 else arguments["video_url"].split("&")[0]
                # Retrieve transcript (tries direct API first, then loader, then external site)
                try:
                    transcript_text = await fetch_transcript_with_timeout(video_url, timeout=60)
                except Exception as e:
                    logger.error('Failed to fetch transcript for %s: %s', video_url, e, exc_info=True)
                    return [TextContent(type="text", text=f"Transcript retrieval failed: {e}")]

                cleaned_content = clean_text(transcript_text)

                # Generate embedding if API key provided
                vector = None
                api_key = os.getenv('GOOGLE_API_KEY')
                if api_key:
                    try:
                        chosen = discover_supported_embedding_model(api_key) or 'textembedding-gecko-001'
                        logger.info('Using embedding model: %s', chosen)
                        emb = GoogleGenerativeAIEmbeddings(model=chosen, google_api_key=api_key, task_type='retrieval_document')
                        vector = emb.embed_documents([cleaned_content])[0]
                        if vector and len(vector) != 768:
                            vector = downsample_vector(vector, 768)
                            logger.info('Down-sampled embedding to 768 dims')
                    except Exception as e:
                        logger.error('Embedding generation failed: %s', e, exc_info=True)
                        vector = None

                # Prepare metadata
                cleaned_metadata = {
                    k: clean_text(str(v)) if isinstance(v, str) else v
                    for k, v in arguments.get("metadata", {}).items()
                }
                try:
                    cleaned_metadata["video_id"] = YoutubeLoader.extract_video_id(youtube_url=video_url)
                except Exception:
                    cleaned_metadata["video_id"] = video_url

                record = {
                    "id": video_url,
                    "text": cleaned_content,
                    "metadata": cleaned_metadata,
                }
                if vector is not None:
                    record["vector"] = vector
                else:
                    logger.info('No vector available; inserting without vector')

                videos_table.add([record])
                return [TextContent(type="text", text=f"Successfully stored video information for {cleaned_metadata.get('video_id')}")]
                
            elif name == "search-transcripts":
                api_key = os.getenv('GOOGLE_API_KEY')
                if api_key:
                    try:
                        chosen = discover_supported_embedding_model(api_key) or 'textembedding-gecko-001'
                        emb = GoogleGenerativeAIEmbeddings(model=chosen, google_api_key=api_key, task_type='retrieval_query')
                        query_vector = emb.embed_query(arguments["query"]) if hasattr(emb, 'embed_query') else emb.embed_documents([arguments["query"]])[0]
                    except Exception as e:
                        logger.error('Embedding query generation failed: %s', e, exc_info=True)
                        return [TextContent(type="text", text=f"Embedding generation failed: {e}")]
                else:
                    return [TextContent(type="text", text="GOOGLE_API_KEY not configured for semantic search")]

                results = videos_table.search(
                    query_vector
                ).limit(int(arguments.get("limit", 3))).to_pandas()

                formatted_results = []
                for result in results.itertuples():
                    formatted_results.append({
                        "video_url": result.id,
                        "metadata": getattr(result, "metadata", {}),
                        "text_sample": result.text[:200] + "..." if len(result.text) > 200 else result.text,
                        "score": float(getattr(result, "_4", 0.0))
                    })
                return [TextContent(type="text", text=str(formatted_results))]
                
            else:
                raise ValueError(f"Unknown tool: {name}")
                
        except Exception as e:
            logger.error(f"Error handling tool call: {e}", exc_info=True)
            # McpError expects an ErrorData object; wrap the error so MCP conveys code+message
            raise McpError(ErrorData(code=INVALID_PARAMS, message=str(e))) from e

    # Create initialization options
    options = server.create_initialization_options()
    logger.debug(f"Created initialization options: {options}")
    
    # Properly use stdio_server as an async context manager
    await server.run(read, write, options, raise_exceptions=True)

async def main():
    try:
        logger.info("Starting YouTube MCP Server...")
        options = {
            "protocolVersion": "0.1.0",
            "capabilities": {}
        }
        async with stdio_server() as (read, write):
            await serve(read, write, options)
    except KeyboardInterrupt:
        logger.info("Server shutting down gracefully...")
        print("\nServer shutting down gracefully...", file=sys.stderr)
    except Exception as e:
        logger.error(f"Fatal error occurred: {e}", exc_info=True)
        print(f"\nFatal error occurred: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Server shutting down...")
