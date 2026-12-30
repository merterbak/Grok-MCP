from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from itertools import groupby
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import ToolAnnotations
from xai_sdk import AsyncClient
from xai_sdk.chat import user, system
from xai_sdk.tools import web_search as xai_web_search, x_search as xai_x_search, code_execution, image_generation as xai_image_generation
from . import __version__
from .path_security import AUDIO_EXTENSIONS, validate_local_file_path
from .utils import encode_image_to_base64, encode_video_to_base64, build_params, usage_footer, XAI_API_KEY, session_path, read_history, load_history, sample_with_history, save_turn, save_generated_image, build_guidelines, code_output, finish_image, finish_video, LARGE_REPLY, save_file, show_pictures, voice_request, sample_with_progress


class GrokServer(MCPServer):
    async def call_tool(self, name, arguments, context=None):
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError as error:
            raise ToolError(f"{error}: {error.__cause__}") from error


mcp = GrokServer(name="Grok MCP Server", version=__version__, instructions="Grok tools from xAI: X (Twitter) and web search, chat, images, videos, speech, transcription, code execution and files. Use them when the user mentions Grok, asks about posts on X, or wants to generate an image, video or speech. Show output URLs as clickable links.")
READONLY = ToolAnnotations(readOnlyHint=True)

# Note: Tools return strings not dicts because if you return a dict it shows up as hard to read raw JSON (lines all side by side for result text output) in the Claude UI and Claude Code.
# Every tool has a docstring so Claude understands what it does better.

@mcp.tool()
async def chat(
    prompt: str,
    session: Optional[str] = None,
    model: str = "grok-4.7",
    system_prompt: Optional[str] = None,
    agent_count: Optional[int] = None,
    service_tier: Optional[str] = None,
    guidelines: Optional[Dict[str, str]] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Send a text prompt to a Grok model and return its reply.

    Replays prior turns from `chats/{session}.json` when a session is given,
    including their files and images, then appends the new user message and
    saves the round trip.

    Args:
        prompt: User message to send to the model.
        session: Optional session name. Loads and appends history to `chats/{session}.json`.
        model: Grok model id (default `grok-4.7`).
        system_prompt: Optional system instruction. Saved with the session and reused on
            later turns until you pass a new one.
        agent_count: 4 or 16. Only valid with `grok-4.20-multi-agent` for multi-agent research.
        service_tier: `"default"` or `"priority"`. Priority is processed faster at a higher token price.
        guidelines: Moderation settings like `{"violence": "decline"}`. Categories are `nsfw`,
            `violence` and `profanity`. Doesn't work with multi-agent models.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the reply (default False).

    Returns:
        The assistant's reply text, plus a token usage and cost footer when `show_usage` is true.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    chat_params = {"model": model}
    if agent_count:
        chat_params["agent_count"] = agent_count
    if service_tier:
        chat_params["service_tier"] = service_tier
    if guidelines:
        chat_params["guidelines"] = build_guidelines(guidelines)
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort

    response = await sample_with_history(client, prompt, session, system_prompt, **chat_params)
    await client.close()

    if session:
        save_turn(session, prompt, response.content, system_prompt)

    footer = usage_footer(response) if show_usage else ""
    return response.content + footer


@mcp.tool(annotations=READONLY)
async def list_chat_sessions():
    """List all local chat sessions stored under `chats/`.

    Returns:
        Markdown list of session names with turn counts and last-message timestamps,
        or a placeholder message when no sessions exist.
    """
    Path("chats").mkdir(exist_ok=True)
    sessions = sorted(Path("chats").glob("*.json"))
    if not sessions:
        return "No chat sessions found."
    result = ["**Chat Sessions:**\n"]
    for s in sessions:
        history = read_history(s)
        turns = len(history) // 2
        last = history[-1]["time"] if history else "empty"
        result.append(f"- `{s.stem}` — {turns} turn(s), last: {last}")
    return "\n".join(result)


@mcp.tool(annotations=READONLY)
async def get_chat_history(session: str = "default"):
    """Return the full message history for a local chat session.

    Args:
        session: Session name to load from `chats/{session}.json` (default `default`).

    Returns:
        Formatted transcript with timestamps, roles and attachments, or a not-found message.
    """
    history = load_history(session)
    if not history:
        return f"No history found for session `{session}`."
    result = [f"**Chat History: `{session}`**\n"]
    for message in history:
        role = message["role"].capitalize()
        time = message["time"]
        attached = "".join(f"\n- Attached: `{item['source'][:200]}`" for item in message.get("attachments", []))
        result.append(f"**[{time}] {role}:** {message['content']}{attached}\n")
    return "\n".join(result)


@mcp.tool()
async def clear_chat_history(session: str = "default"):
    """Delete the local history file for a chat session.

    Only removes the client-side JSON file. Server-side stored responses are untouched.

    Args:
        session: Session name whose `chats/{session}.json` file should be deleted.

    Returns:
        Confirmation string or a not-found message.
    """
    path = session_path(session)
    if not path.exists():
        return f"No session `{session}` found."
    path.unlink()
    return f"Cleared history for session `{session}`."


@mcp.tool(annotations=READONLY)
async def list_models():
    """List all Grok language and image models with live pricing from the xAI API.

    Returns:
        Markdown sections for language models (input/output $/M tokens) and
        image generation models ($/image), each with the model's release date.
        The real image price also depends on quality and resolution.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    models_info = []

    models_info.append("# Language Models\n")
    for m in await client.models.list_language_models():
        date = m.created.ToDatetime().strftime('%d %b %Y')
        inp = m.prompt_text_token_price / 10000
        out = m.completion_text_token_price / 10000
        models_info.append(f"**{m.name}** — {date}")
        models_info.append(f"  Input: ${inp:g}/M · Output: ${out:g}/M\n")

    models_info.append("# Image Generation Models\n")
    for m in await client.models.list_image_generation_models():
        date = m.created.ToDatetime().strftime('%d %b %Y')
        price = m.image_price / 10000000000
        models_info.append(f"**{m.name}** — {date}")
        models_info.append(f"  ${price:g} per image\n")

    await client.close()
    return "\n".join(models_info)


@mcp.tool()
async def generate_image(
    prompt: str,
    model: str = "grok-imagine-image",
    image_paths: Optional[List[str]] = None,
    image_urls: Optional[List[str]] = None,
    n: int = 1,
    image_format: str = "url",
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
    quality: Optional[str] = None,
    save: bool = False,
    show_usage: bool = False,
):
    """Generate new images or edit existing ones with Grok Imagine.

    Pass `image_paths` and/or `image_urls` to edit images or use them as
    visual references. Up to 5 references are combined in a single call.

    Args:
        prompt: Image description, or the edit instruction when references are provided.
        model: Image model: `grok-imagine-image` (default, $0.02/image) or
            `grok-imagine-image-2.0` (higher quality, from $0.04/image, supports `quality`).
        image_paths: Local image files (JPG/PNG) used as edit sources or references.
        image_urls: Public image URLs used as edit sources or references.
        n: Number of images to generate (1–10).
        image_format: `"url"` (default) or `"base64"`. Base64 responses carry no URL,
            so they are always saved locally.
        aspect_ratio: Aspect ratio like `"16:9"`, `"1:1"`, or `"9:16"`.
        resolution: `"1k"` or `"2k"`.
        quality: `"low"` or `"medium"`. Only for `grok-imagine-image-2.0`. When omitted the
            API picks automatically (low for generation, medium for editing).
        save: Write each image to `images/` and report the local path instead of the
            remote URL. Remote URLs are temporary, so save anything you want to keep.
        show_usage: Append a token usage and cost footer to the result (default False).

    Returns:
        Markdown block listing each image as a saved local path when saving, otherwise
        as a temporary remote URL. The images are attached before the text in the same
        order, up to 750 KB in total. `2k` images are larger, so only their path or URL comes.
    """
    client = AsyncClient(api_key=XAI_API_KEY)

    params = {"model": model, "prompt": prompt, "n": n, "image_format": image_format}

    refs = []
    if image_paths:
        for path in image_paths:
            base64_string = encode_image_to_base64(path)
            ext = Path(path).suffix.lower().replace('.', '')
            refs.append(f"data:image/{ext};base64,{base64_string}")
    if image_urls:
        refs.extend(image_urls)

    if refs:
        params["image_urls"] = refs

    if aspect_ratio:
        params["aspect_ratio"] = aspect_ratio
    if resolution:
        params["resolution"] = resolution
    if quality:
        params["quality"] = quality

    images = await client.image.sample_batch(**params)
    await client.close()

    save_locally = save or image_format == "base64"

    result = ["## Generated Image(s)\n\n"]
    made = []
    for i, img in enumerate(images, 1):
        if not img.respect_moderation:
            result.append(f"\n**Image {i}:** blocked by moderation\n\n")
        elif save_locally or resolution != "2k":
            location, data = await finish_image(img, i, image_format, save_locally)
            result.append(f"\n**Image {i}:** {location}\n\n")
            made.append(data)
        else:
            result.append(f"\n**Image {i}:** {img.url}\n\n")
    footer = usage_footer(*images[:1]) if show_usage else ""
    return [*show_pictures(made), "\n".join(result) + footer]


@mcp.tool()
async def generate_video(
    prompt: str,
    ctx: Context,
    model: str = "grok-imagine-video",
    image_path: Optional[str] = None,
    image_url: Optional[str] = None,
    video_path: Optional[str] = None,
    video_url: Optional[str] = None,
    reference_image_paths: Optional[List[str]] = None,
    reference_image_urls: Optional[List[str]] = None,
    duration: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
    save: bool = False,
    show_usage: bool = False,
):
    """Generate or edit videos with Grok Imagine.

    Text-to-video by default. Provide an image to animate (image-to-video), or
    a source video to edit. Only one mode per call. Reference images can be
    added to guide style and subjects. If the video takes longer than about
    40 seconds, the reply is a request ID for `get_video` instead.

    Args:
        prompt: Video description, or the edit instruction for video editing.
        model: Video model: `grok-imagine-video` (default, $0.05/s, the only one that edits videos),
            `grok-imagine-video-1.5-lite` (cheapest, from $0.02/s, no reference images) or
            `grok-imagine-video-1.5` (best quality, from $0.08/s).
        image_path: Local image to use as the starting frame.
        image_url: Public image URL to use as the starting frame.
        video_path: Local video to edit (.mp4, ≤ 8.7s). Local files can total about 15 MB per call.
        video_url: Public video URL to edit (.mp4, ≤ 8.7s).
        reference_image_paths: Local images used as style/subject references.
        reference_image_urls: Public image URLs used as style/subject references.
        duration: Video length in seconds (1–15, ignored when editing).
        aspect_ratio: Aspect ratio like `"16:9"` or `"9:16"` (ignored when editing).
        resolution: `"480p"`, `"720p"` or `"1080p"` (ignored when editing). 1080p needs a 1.5 model.
        save: Also write the video to `videos/`. The URL stops working after 24 hours.
        show_usage: Append a token usage and cost footer to the result (default False).

    Returns:
        Markdown block with the generated video URL and actual duration, or a request ID
        when the video isn't ready yet.
    """
    client = AsyncClient(api_key=XAI_API_KEY)

    params = {
        "model": model,
        "prompt": prompt
    }
    
    if image_path:
        base64_string = encode_image_to_base64(image_path)
        ext = Path(image_path).suffix.lower().replace('.', '')
        params["image_url"] = f"data:image/{ext};base64,{base64_string}"
    elif image_url:
        params["image_url"] = image_url
    
    if video_path:
        base64_string = encode_video_to_base64(video_path)
        ext = Path(video_path).suffix.lower().replace('.', '')
        params["video_url"] = f"data:video/{ext};base64,{base64_string}"
    elif video_url:
        params["video_url"] = video_url

    refs = []
    if reference_image_paths:
        for path in reference_image_paths:
            base64_string = encode_image_to_base64(path)
            ext = Path(path).suffix.lower().replace('.', '')
            refs.append(f"data:image/{ext};base64,{base64_string}")
    if reference_image_urls:
        refs.extend(reference_image_urls)
    if refs:
        params["reference_image_urls"] = refs

    if duration:
        params["duration"] = duration
    if aspect_ratio:
        params["aspect_ratio"] = aspect_ratio
    if resolution:
        params["resolution"] = resolution

    started = await client.video.start(**params)
    result = await finish_video(client, ctx, started.request_id, "Generated Video", save, show_usage)
    await client.close()
    return result


@mcp.tool()
async def extend_video(
    prompt: str,
    ctx: Context,
    video_path: Optional[str] = None,
    video_url: Optional[str] = None,
    model: str = "grok-imagine-video",
    duration: Optional[int] = None,
    save: bool = False,
    show_usage: bool = False,
):
    """Extend an existing video with a follow-up prompt.

    Continues a local video or a video URL seamlessly from its last frame. `duration` sets
    the length of the extension only, not the total output. For example, a
    10 second input plus `duration=5` yields a 15 second final video. If it takes
    longer than about 40 seconds, the reply is a request ID for `get_video` instead.

    Args:
        prompt: What should happen in the extended segment.
        video_path: Local source video (.mp4, 2–15 s, up to about 15 MB).
        video_url: Public URL of the source video (.mp4, 2–15 s).
        model: Video model (default `grok-imagine-video`, the only one that extends videos).
        duration: Length of the extension in seconds (2–10, default 6).
        save: Also write the video to `videos/`. The URL stops working after 24 hours.
        show_usage: Append a token usage and cost footer to the result (default False).

    Returns:
        Markdown block with the extended video URL and the added length, or a request ID
        when the video isn't ready yet.
    """
    client = AsyncClient(api_key=XAI_API_KEY)

    params = {"model": model, "prompt": prompt}
    if video_path:
        base64_string = encode_video_to_base64(video_path)
        ext = Path(video_path).suffix.lower().replace('.', '')
        params["video_url"] = f"data:video/{ext};base64,{base64_string}"
    elif video_url:
        params["video_url"] = video_url
    if duration:
        params["duration"] = duration

    started = await client.video.extend_start(**params)
    result = await finish_video(client, ctx, started.request_id, "Extended Video", save, show_usage)
    await client.close()
    return result


@mcp.tool()
async def get_video(request_id: str, ctx: Context, save: bool = False, show_usage: bool = False):
    """Get a video that wasn't ready when `generate_video` or `extend_video` returned.

    Waits up to about 40 seconds. If the video still isn't ready, call this again.

    Args:
        request_id: ID returned by `generate_video` or `extend_video`.
        save: Also write the video to `videos/`. The URL stops working after 24 hours.
        show_usage: Append a token usage and cost footer to the result (default False).

    Returns:
        Markdown block with the video URL and duration, or a note that it isn't ready yet.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    result = await finish_video(client, ctx, request_id, "Video", save, show_usage)
    await client.close()
    return result


@mcp.tool()
async def text_to_speech(
    text: str,
    voice: str = "eve",
    language: str = "auto",
    speed: float = 1.0,
):
    """Read a text aloud with a Grok voice and save it as an MP3 under `audio/`.

    Costs $15 per 1M characters, so 1,000 characters are about 1.5 cents.

    Args:
        text: Text to speak, up to 60,000 characters. Split texts over 10,000 into several
            calls, because some clients stop waiting after a minute. Tags like `[pause]`,
            `[laugh]` or `<whisper>...</whisper>` change the delivery.
        voice: Voice id (default `eve`). Female voices include `eve`, `ara`, `iris` and `luna`,
            male voices `rex`, `leo`, `sal` and `orion`. Every voice speaks every language.
        language: Language code like `"en"` or `"tr"`, or `"auto"` (default) to detect it.
        speed: Speech speed from 0.7 to 1.5 (default 1.0).

    Returns:
        Markdown block with the path of the saved MP3.
    """
    params = {"text": text, "voice_id": voice, "language": language, "speed": speed}
    response = await voice_request("tts", json=params)
    path = save_file(response.content, "speech.mp3", "audio")
    return f"## Generated Speech\n\n\n**Saved to:** `{path}`\n\n"


@mcp.tool(annotations=READONLY)
async def speech_to_text(
    audio_path: Optional[str] = None,
    audio_url: Optional[str] = None,
    language: Optional[str] = None,
    diarize: bool = False,
    keyterms: Optional[List[str]] = None,
):
    """Transcribe an audio or video file with Grok.

    Takes a local file or a public URL, up to 500 MB. MP3, WAV, M4A, OGG, FLAC, MP4, MOV,
    WebM and similar formats work. Costs $0.10 per hour of audio.

    Args:
        audio_path: Local audio or video file to transcribe.
        audio_url: Public URL of the file, instead of `audio_path`.
        language: Language code like `"en"` or `"tr"`. Detected automatically when omitted.
        diarize: Split the transcript by speaker (default False).
        keyterms: Names and special terms in the recording, to get them spelled right.

    Returns:
        Markdown block with the transcript, detected language and duration, or a placeholder
        when nobody speaks.
    """
    if not audio_path and not audio_url:
        raise ValueError("Pass audio_path or audio_url")

    params = build_params(language=language, diarize=diarize, keyterm=keyterms)
    if audio_path:
        safe_audio_path = validate_local_file_path(audio_path, allowed_extensions=AUDIO_EXTENSIONS)
        with open(safe_audio_path, "rb") as audio:
            response = await voice_request("stt", data=params, files={"file": audio})
    else:
        response = await voice_request("stt", data=params, files={"url": (None, audio_url)})
    result = response.json()

    text = result["text"]
    if diarize:
        lines = []
        for speaker, words in groupby(result.get("words", []), key=lambda word: word["speaker"]):
            lines.append(f"**Speaker {speaker + 1}:** " + " ".join(word["text"] for word in words))
        text = "\n\n".join(lines)
    if not text:
        return "No speech found."
    return f"## Transcript\n\n\n{text}\n\n\n**Language:** {result['language']}\n\n\n**Duration:** {result['duration']}s\n\n"


@mcp.tool()
async def chat_with_vision(
    prompt: str,
    session: Optional[str] = None,
    model: str = "grok-4.7",
    image_paths: Optional[List[str]] = None,
    image_urls: Optional[List[str]] = None,
    detail: str = "auto",
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Analyze one or more images with a Grok vision model.

    Accepts local image paths and/or public URLs in the same call. Local images
    are sent as base64 data URIs (JPG, PNG or WebP, about 15 MB in total per call).

    Args:
        prompt: Question or instruction about the image(s).
        session: Optional session name for persistent history in `chats/{session}.json`.
            Later turns see the images again, also in `chat` with the same session.
        model: Vision-capable Grok model (default `grok-4.7`).
        image_paths: Local image file paths to analyze.
        image_urls: Public image URLs to analyze.
        detail: Image detail level. One of `"auto"`, `"low"`, or `"high"`.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the reply (default False).

    Returns:
        The model's textual answer about the image(s).
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    attachments = []
    if image_paths:
        for path in image_paths:
            ext = Path(path).suffix.lower().replace('.', '')
            if ext not in ["jpg", "jpeg", "png", "webp"]:
                raise ValueError(f"Unsupported image type: {ext}")
            attachments.append({"type": "image", "source": str(Path(path).resolve()), "detail": detail})

    if image_urls:
        for url in image_urls:
            attachments.append({"type": "image", "source": url, "detail": detail})

    chat_params = {"model": model, "store_messages": False}
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort

    response = await sample_with_history(client, prompt, session, attachments=attachments, **chat_params)
    await client.close()

    if session:
        save_turn(session, prompt, response.content, attachments=attachments)

    footer = usage_footer(response) if show_usage else ""
    return response.content + footer

@mcp.tool(annotations=READONLY)
async def web_search(
    prompt: str,
    ctx: Context,
    model: str = "grok-4.7",
    allowed_domains: Optional[List[str]] = None,
    excluded_domains: Optional[List[str]] = None,
    enable_image_understanding: bool = False,
    enable_image_search: bool = False,
    include_inline_citations: bool = False,
    max_turns: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Answer a query using agentic real-time web search.

    Grok browses the web across multiple turns, optionally inspecting images on
    pages, then synthesizes an answer with citations.

    Args:
        prompt: Search query or research question.
        model: Grok model used to drive the agent (default `grok-4.7`).
        allowed_domains: Restrict search to these domains (max 5, mutually exclusive with excluded).
        excluded_domains: Exclude these domains from search (max 5).
        enable_image_understanding: Let the agent analyze images it encounters.
        enable_image_search: Let the agent search for and return image results.
        include_inline_citations: Embed `[1]`-style citation markers into the answer text.
        max_turns: Cap the agent's reasoning/tool turns. 1–2 is enough for a quick lookup,
            3–5 for most research. Fewer turns are faster.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the answer (default False).

    Returns:
        Markdown with the answer body followed by a `**Sources:**` list of cited URLs.
    """
    if allowed_domains and excluded_domains:
        raise ValueError("Cannot specify both allowed_domains and excluded_domains")
    if allowed_domains and len(allowed_domains) > 5:
        raise ValueError("allowed_domains max 5")
    if excluded_domains and len(excluded_domains) > 5:
        raise ValueError("excluded_domains max 5")
    
    client = AsyncClient(api_key=XAI_API_KEY)
    
    tool_params = build_params(
        allowed_domains=allowed_domains,
        excluded_domains=excluded_domains,
        enable_image_understanding=enable_image_understanding,
        enable_image_search=enable_image_search,
    )
    
    include_options = []
    if include_inline_citations:
        include_options.append("inline_citations")
    
    chat_params = {"model": model, "tools": [xai_web_search(**tool_params)]}
    if include_options:
        chat_params["include"] = include_options
    if max_turns:
        chat_params["max_turns"] = max_turns
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort
    
    chat = client.chat.create(**chat_params)
    chat.append(user(prompt))
    response = await sample_with_progress(chat, ctx)
    
    await client.close()

    result = [response.content]
    if response.citations:
        result.append("\n\n**Sources:**")
        for url in response.citations:
            result.append(f"- {url}")
    footer = usage_footer(response) if show_usage else ""
    return "\n".join(result) + footer


@mcp.tool(annotations=READONLY)
async def x_search(
    prompt: str,
    ctx: Context,
    model: str = "grok-4.7",
    allowed_x_handles: Optional[List[str]] = None,
    excluded_x_handles: Optional[List[str]] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    enable_image_understanding: bool = False,
    enable_video_understanding: bool = False,
    include_inline_citations: bool = False,
    max_turns: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Answer a query using agentic search over X (Twitter).

    Searches posts, threads, and users on X. Can filter by handle allow/deny
    lists and a date range, and optionally analyze images/videos attached to posts.

    Args:
        prompt: Search query or question about X content.
        model: Grok model driving the agent (default `grok-4.7`).
        allowed_x_handles: Restrict search to these handles (max 20, mutually exclusive with excluded).
        excluded_x_handles: Exclude these handles (max 20).
        from_date: Inclusive start date as `DD-MM-YYYY`.
        to_date: Inclusive end date as `DD-MM-YYYY`.
        enable_image_understanding: Let the agent analyze images in posts.
        enable_video_understanding: Let the agent analyze videos in posts (X Search only).
        include_inline_citations: Embed `[1]`-style citation markers into the answer.
        max_turns: Cap the agent's reasoning/tool turns. 1–2 is enough for a quick lookup,
            3–5 for most research. Fewer turns are faster.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the answer (default False).

    Returns:
        Markdown with the answer body followed by a `**Sources:**` list of cited posts.
    """
    if allowed_x_handles and excluded_x_handles:
        raise ValueError("Cannot specify both allowed_x_handles and excluded_x_handles")
    if allowed_x_handles and len(allowed_x_handles) > 20:
        raise ValueError("allowed_x_handles max 20")
    if excluded_x_handles and len(excluded_x_handles) > 20:
        raise ValueError("excluded_x_handles max 20")
    
    client = AsyncClient(api_key=XAI_API_KEY)
    
    tool_params = build_params(
        allowed_x_handles=allowed_x_handles,
        excluded_x_handles=excluded_x_handles,
        from_date=datetime.strptime(from_date, "%d-%m-%Y") if from_date else None,
        to_date=datetime.strptime(to_date, "%d-%m-%Y") if to_date else None,
        enable_image_understanding=enable_image_understanding,
        enable_video_understanding=enable_video_understanding,
    )
    
    include_options = []
    if include_inline_citations:
        include_options.append("inline_citations")
    
    chat_params = {"model": model, "tools": [xai_x_search(**tool_params)]}
    if include_options:
        chat_params["include"] = include_options
    if max_turns:
        chat_params["max_turns"] = max_turns
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort
    
    chat = client.chat.create(**chat_params)
    chat.append(user(prompt))
    response = await sample_with_progress(chat, ctx)
    
    await client.close()

    result = [response.content]
    if response.citations:
        result.append("\n\n**Sources:**")
        for url in response.citations:
            result.append(f"- {url}")
    footer = usage_footer(response) if show_usage else ""
    return "\n".join(result) + footer


@mcp.tool()
async def code_executor(
    prompt: str,
    ctx: Context,
    model: str = "grok-4.7",
    max_turns: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Solve a task by letting Grok run Python in a stateful sandbox.

    The agent iteratively writes and executes Python (with common scientific
    libraries) to arrive at a numeric, data, or analysis answer.

    Args:
        prompt: Task or question requiring computation.
        model: Grok model driving the agent (default `grok-4.7`).
        max_turns: Cap the number of reasoning/execution turns.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the answer (default False).

    Returns:
        Markdown with the final answer, then what each code run printed, then the paths of
        the files the code made, saved under `images/`. Common types like PNG, CSV, XLSX and
        PDF come back, SVG doesn't. PNG and JPEG files are attached before the text in the
        same order, up to 750 KB in total.
    """
    client = AsyncClient(api_key=XAI_API_KEY, channel_options=LARGE_REPLY)
    
    chat_params = {"model": model, "tools": [code_execution()], "include": ["code_execution_call_output"]}
    if max_turns:
        chat_params["max_turns"] = max_turns
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort
    
    chat = client.chat.create(**chat_params)
    chat.append(user(prompt))
    response = await sample_with_progress(chat, ctx)
    
    await client.close()

    lines, made = code_output(response)
    result = [response.content] + lines
    footer = usage_footer(response) if show_usage else ""
    return [*show_pictures(made), "\n".join(result) + footer]


@mcp.tool()
async def grok_agent(
    prompt: str,
    ctx: Context,
    session: Optional[str] = None,
    model: str = "grok-4.7",
    file_ids: Optional[List[str]] = None,
    image_urls: Optional[List[str]] = None,
    image_paths: Optional[List[str]] = None,
    use_web_search: bool = False,
    use_x_search: bool = False,
    use_code_execution: bool = False,
    use_image_generation: bool = False,
    image_generation_action: Optional[str] = None,
    allowed_domains: Optional[List[str]] = None,
    excluded_domains: Optional[List[str]] = None,
    allowed_x_handles: Optional[List[str]] = None,
    excluded_x_handles: Optional[List[str]] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    enable_image_understanding: bool = False,
    enable_video_understanding: bool = False,
    enable_image_search: bool = False,
    include_inline_citations: bool = False,
    system_prompt: Optional[str] = None,
    max_turns: Optional[int] = None,
    agent_count: Optional[int] = None,
    service_tier: Optional[str] = None,
    guidelines: Optional[Dict[str, str]] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """All-in-one Grok agent combining files, vision, web/X search, code execution, and image generation.

    Enable any subset of tools and attach any mix of uploaded files and images.
    The agent decides which tools to use per turn. Supports optional local
    session history and multi-agent research via `agent_count`.

    Args:
        prompt: Task or question for the agent.
        session: Optional session name for persistent history in `chats/{session}.json`.
            Later turns see the files and images again, including generated ones.
        model: Grok model driving the agent (default `grok-4.7`).
        file_ids: IDs of previously uploaded files to attach as context.
        image_urls: Public image URLs to attach.
        image_paths: Local image files to attach (sent as base64 data URIs).
        use_web_search: Enable the agentic web search tool.
        use_x_search: Enable the agentic X (Twitter) search tool.
        use_code_execution: Enable the Python code execution tool.
        use_image_generation: Enable the server-side image generation tool, letting the agent
            create and edit images mid-conversation. Images are saved under `images/`.
        image_generation_action: Which image capabilities to expose: `"auto"` (default, generate
            and edit), `"generate"` (text-to-image only), or `"edit"` (editing only).
        allowed_domains: Web search allow-list (max 5, mutually exclusive with excluded).
        excluded_domains: Web search deny-list (max 5).
        allowed_x_handles: X search handle allow-list (max 20, mutually exclusive with excluded).
        excluded_x_handles: X search handle deny-list (max 20).
        from_date: X search inclusive start date as `DD-MM-YYYY`.
        to_date: X search inclusive end date as `DD-MM-YYYY`.
        enable_image_understanding: Let search tools analyze images they encounter.
        enable_video_understanding: Let X search analyze videos in posts.
        enable_image_search: Let web search find and return image results.
        include_inline_citations: Embed `[1]`-style citation markers into the answer.
        system_prompt: Optional system instruction. Saved with the session and reused on
            later turns until you pass a new one.
        max_turns: Cap the agent's reasoning/tool turns. 1–2 is enough for a quick lookup,
            3–5 for most research. Fewer turns are faster.
        agent_count: 4 or 16. Only valid with `grok-4.20-multi-agent`.
        service_tier: `"default"` or `"priority"`. Priority is processed faster at a higher token price.
        guidelines: Moderation settings like `{"violence": "decline"}`. Categories are `nsfw`,
            `violence` and `profanity`. Doesn't work with multi-agent models.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the answer (default False).

    Returns:
        Markdown with the answer body, then `**Code Output(s):**` blocks when the agent ran code
        and a `**Files:**` list of the files that code made, saved under `images/`, then a
        `**Generated Images:**` list of saved file paths when the agent produced images, then a
        `**Sources:**` list when citations exist. The images are attached before the text in the
        same order, up to 750 KB in total.
    """
    client = AsyncClient(api_key=XAI_API_KEY, channel_options=LARGE_REPLY)

    tools = []
    if use_web_search:
        web_params = build_params(
            allowed_domains=allowed_domains,
            excluded_domains=excluded_domains,
            enable_image_understanding=enable_image_understanding,
            enable_image_search=enable_image_search,
        )
        tools.append(xai_web_search(**web_params))
    
    if use_x_search:
        x_params = build_params(
            allowed_x_handles=allowed_x_handles,
            excluded_x_handles=excluded_x_handles,
            from_date=datetime.strptime(from_date, "%d-%m-%Y") if from_date else None,
            to_date=datetime.strptime(to_date, "%d-%m-%Y") if to_date else None,
            enable_image_understanding=enable_image_understanding,
            enable_video_understanding=enable_video_understanding,
        )
        tools.append(xai_x_search(**x_params))
    
    if use_code_execution:
        tools.append(code_execution())

    if use_image_generation:
        tools.append(xai_image_generation(action=image_generation_action))

    include_options = ["code_execution_call_output"]
    if include_inline_citations:
        include_options.append("inline_citations")
    
    chat_params = {"model": model, "include": include_options}
    if tools:
        chat_params["tools"] = tools
    if max_turns:
        chat_params["max_turns"] = max_turns
    if agent_count:
        chat_params["agent_count"] = agent_count
    if service_tier:
        chat_params["service_tier"] = service_tier
    if guidelines:
        chat_params["guidelines"] = build_guidelines(guidelines)
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort

    attachments = []
    
    if file_ids:
        for fid in file_ids:
            attachments.append({"type": "file", "source": fid})
    
    if image_urls:
        for url in image_urls:
            attachments.append({"type": "image", "source": url})
    
    if image_paths:
        for path in image_paths:
            attachments.append({"type": "image", "source": str(Path(path).resolve())})
    
    response = await sample_with_history(client, prompt, session, system_prompt, attachments, ctx, **chat_params)
    await client.close()

    lines, made = code_output(response)
    result = [response.content] + lines
    generated = []
    if response.image_outputs:
        result.append("\n\n**Generated Images:**")
        for i, output in enumerate(response.image_outputs, 1):
            path = save_generated_image(output.image, output.mime_type, i)
            made.append(output.image)
            generated.append({"type": "image", "source": str(path)})
            ref = f" (id `{output.image_uuid}`)" if output.image_uuid else ""
            result.append(f"- Image {i}: `{path}`{ref}")

    if session:
        save_turn(session, prompt, response.content, system_prompt, attachments, generated)

    if response.citations:
        result.append("\n\n**Sources:**")
        for url in response.citations:
            result.append(f"- {url}")
    footer = usage_footer(response) if show_usage else ""
    return [*show_pictures(made), "\n".join(result) + footer]


@mcp.tool()
async def stateful_chat(
    prompt: str,
    model: str = "grok-4.7",
    response_id: Optional[str] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Continue a server-side stored conversation using xAI's deferred/stateful chat.

    The xAI API stores every turn so the client only needs to send the latest
    prompt plus `previous_response_id`. Omit `response_id` to start a new thread.
    xAI deletes stored turns after 30 days.

    Args:
        prompt: User message to append.
        model: Grok model id (default `grok-4.7`).
        response_id: ID of the previous response to continue from (omit to start fresh).
        system_prompt: Optional system instruction. Applied only on the first turn.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the reply (default False).

    Returns:
        Assistant reply followed by the new `**Response ID:**` to pass back next turn.
    """
    client = AsyncClient(api_key=XAI_API_KEY)

    chat_params = {"model": model, "store_messages": True}
    if response_id:
        chat_params["previous_response_id"] = response_id
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort
    
    chat = client.chat.create(**chat_params)
    if system_prompt and not response_id:
        chat.append(system(system_prompt))
    chat.append(user(prompt))
    
    response = await chat.sample()
    await client.close()

    footer = usage_footer(response) if show_usage else ""
    return f"{response.content}\n\n**Response ID:** `{response.id}`" + footer


@mcp.tool(annotations=READONLY)
async def retrieve_stateful_response(response_id: str):
    """Fetch a stored chat completion from xAI by its response ID.

    Args:
        response_id: ID returned by a prior `stateful_chat` call.

    Returns:
        The stored assistant reply and its `**Response ID:**`, or a not-found message.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    responses = await client.chat.get_stored_completion(response_id)
    await client.close()
    if not responses:
        return f"No response found for id {response_id}"
    response = responses[0] if isinstance(responses, list) else responses
    return f"{response.content}\n\n**Response ID:** `{response.id}`"


@mcp.tool()
async def delete_stateful_response(response_id: str):
    """Delete a stored chat completion from xAI's servers.

    Args:
        response_id: ID of the stored response to remove.

    Returns:
        Confirmation string with the deleted response ID.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    await client.chat.delete_stored_completion(response_id)
    await client.close()
    return f"Deleted response `{response_id}`"


@mcp.tool()
async def upload_file(file_path: str, expires_after: Optional[int] = None):
    """Upload a local file to xAI so it can be attached to later chats.

    Supported types include PDFs and text documents (see xAI file docs). The
    returned file ID can be passed to `chat_with_files` or `grok_agent`.

    Args:
        file_path: Absolute or relative path to the local file.
        expires_after: Optional TTL in seconds, from 3600 (1 hour) to 2592000 (30 days).
            The file is deleted from xAI automatically once it expires (omit to keep
            the file indefinitely).

    Returns:
        Markdown block with the assigned file ID, filename, and size.
    """
    client = AsyncClient(api_key=XAI_API_KEY)

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found {file_path}")

    upload_params = {}
    if expires_after:
        upload_params["expires_after"] = expires_after

    uploaded = await client.files.upload(file_path, **upload_params)
    await client.close()

    result = f"**File uploaded successfully**\n- **File ID:** `{uploaded.id}`\n- **Filename:** {uploaded.filename}\n- **Size:** {uploaded.size} bytes"
    if expires_after:
        result += f"\n- **Expires after:** {expires_after} seconds"
    return result


@mcp.tool(annotations=READONLY)
async def list_files(
    limit: int = 100,
    order: str = "desc",
    sort_by: str = "created_at",
    pagination_token: Optional[str] = None,
):
    """List files previously uploaded to xAI.

    Args:
        limit: Maximum number of files to return (default and highest 100).
        order: `"asc"` or `"desc"` sort order (default `"desc"`).
        sort_by: Field to sort by: `"created_at"`, `"filename"` or `"size"`.
        pagination_token: Token from the previous reply, to get the next page.

    Returns:
        Markdown list of files with ID, filename, and size, or a placeholder when empty.
        Ends with a token for the next page when there are more files.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    response = await client.files.list(limit=limit, order=order, sort_by=sort_by, pagination_token=pagination_token)
    await client.close()
    
    if not response.data:
        return "No files found."
    result = ["**Files:**\n"]
    for f in response.data:
        result.append(f"- `{f.id}` — {f.filename} ({f.size} bytes)")
    if response.pagination_token:
        result.append(f"\nThere are more files. Next page: `pagination_token={response.pagination_token}`")
    return "\n".join(result)


@mcp.tool(annotations=READONLY)
async def get_file(file_id: str):
    """Fetch metadata for a single uploaded file.

    Args:
        file_id: ID returned by `upload_file`.

    Returns:
        Markdown block with the file's ID, filename, size, and creation time.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    file_info = await client.files.get(file_id)
    await client.close()
    
    created = file_info.created_at.ToDatetime().strftime('%d %b %Y %H:%M UTC')
    return f"**File ID:** `{file_info.id}`\n**Filename:** {file_info.filename}\n**Size:** {file_info.size} bytes\n**Created:** {created}"


@mcp.tool()
async def get_file_content(file_id: str, max_bytes: int = 500000):
    """Download the raw content of an uploaded file as text.

    Bytes are decoded as UTF-8 with replacement for invalid sequences. Output
    is truncated to `max_bytes` to avoid overwhelming the response.

    Args:
        file_id: ID of the uploaded file.
        max_bytes: Maximum bytes to return (default 500 000).

    Returns:
        File text, with a truncation note appended when the content exceeds `max_bytes`.
        Files that aren't plain text, like PDFs, are saved to `files/` and only the path comes back.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    content = await client.files.content(file_id)
    file_info = await client.files.get(file_id)
    await client.close()

    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        path = save_file(content, file_info.filename, "files")
        return f"This file isn't plain text. **Saved to:** `{path}`"

    total_size = len(content)
    truncated = total_size > max_bytes
    
    if truncated:
        content = content[:max_bytes]
    
    text = content.decode("utf-8", errors="replace")
    note = f"\n\n*[Truncated: showing {len(content):,} of {total_size:,} bytes]*" if truncated else ""
    return text + note


@mcp.tool()
async def delete_file(file_id: str):
    """Permanently delete an uploaded file from xAI.

    Args:
        file_id: ID of the file to remove.

    Returns:
        Confirmation string with the deleted file ID.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    delete_response = await client.files.delete(file_id)
    await client.close()
    
    return f"Deleted file `{delete_response.id}`"


@mcp.tool()
async def chat_with_files(
    prompt: str,
    file_ids: Optional[List[str]] = None,
    file_paths: Optional[List[str]] = None,
    file_urls: Optional[List[str]] = None,
    session: Optional[str] = None,
    model: str = "grok-4.7",
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    show_usage: bool = False,
):
    """Chat with Grok using one or more files as context.

    Accepts local paths, public URLs and uploaded file IDs in the same call. Paths and
    URLs need no `upload_file` first and leave no file in the xAI account. Optional
    `session` persists local chat history across calls.

    Args:
        prompt: Question or instruction about the attached files.
        file_ids: IDs of files previously returned by `upload_file`.
        file_paths: Local files to attach, about 19 MB in total per call. Use `upload_file`
            for bigger ones.
        file_urls: Public file URLs to attach.
        session: Optional session name for persistent history in `chats/{session}.json`.
            Later turns see the files again, also in `chat` with the same session.
        model: Grok model id (default `grok-4.7`).
        system_prompt: Optional system instruction. Saved with the session and reused on
            later turns until you pass a new one.
        reasoning_effort: `"low"`, `"medium"`, `"high"` or `"xhigh"`. Defaults to the model's own
            setting (`high` on grok-4.6 and grok-4.7).
        show_usage: Append a token usage and cost footer to the reply (default False).

    Returns:
        Assistant reply, followed by a `**Sources:**` list when the model cites URLs.
    """
    client = AsyncClient(api_key=XAI_API_KEY)
    attachments = []
    if file_ids:
        for fid in file_ids:
            attachments.append({"type": "file", "source": fid})
    if file_paths:
        for path in file_paths:
            attachments.append({"type": "file", "source": str(Path(path).resolve())})
    if file_urls:
        for url in file_urls:
            attachments.append({"type": "file", "source": url})

    chat_params = {"model": model}
    if reasoning_effort:
        chat_params["reasoning_effort"] = reasoning_effort

    response = await sample_with_history(client, prompt, session, system_prompt, attachments, **chat_params)
    await client.close()

    if session:
        save_turn(session, prompt, response.content, system_prompt, attachments)

    result = [response.content]
    if response.citations:
        result.append("\n\n**Sources:**")
        for url in response.citations:
            result.append(f"- {url}")
    footer = usage_footer(response) if show_usage else ""
    return "\n".join(result) + footer


def main():
    mcp.run(transport='stdio')


if __name__ == "__main__":
    main()
