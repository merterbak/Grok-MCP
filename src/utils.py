import os
import re
import json
import base64
import asyncio
from pathlib import Path
from datetime import datetime
from time import monotonic
import grpc
import httpx
from dotenv import load_dotenv
from mcp.server.mcpserver import Image
from xai_sdk.chat import user, system, assistant, image, file
from xai_sdk.proto import deferred_pb2
from xai_sdk.tools import get_tool_call_type
from xai_sdk.video import VideoResponse, VideoGenerationError
from .path_security import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, validate_local_file_path

load_dotenv(Path(__file__).parent.parent / ".env")
load_dotenv(Path(__file__).parent.parent / "example.env")

XAI_API_KEY = os.getenv("XAI_API_KEY", "")
VIDEO_WAIT = 40
MAX_ATTACHMENTS = 19_000_000
MAX_PICTURES = 750_000
LARGE_REPLY = [("grpc.max_receive_message_length", -1)]


def encode_image_to_base64(image_path: str):
    path = validate_local_file_path(image_path, allowed_extensions=IMAGE_EXTENSIONS)
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def encode_video_to_base64(video_path: str):
    path = validate_local_file_path(video_path, allowed_extensions=VIDEO_EXTENSIONS)
    with open(path, "rb") as video_file:
        return base64.b64encode(video_file.read()).decode("utf-8")


def usage_footer(*responses):
    prompt_tokens = completion_tokens = reasoning_tokens = 0
    cost = 0.0
    has_cost = False
    for response in responses:
        usage = response.usage
        if usage:
            prompt_tokens += usage.prompt_tokens
            completion_tokens += usage.completion_tokens
            reasoning_tokens += usage.reasoning_tokens
        if response.cost_usd is not None:
            cost += response.cost_usd
            has_cost = True

    parts = []
    if prompt_tokens or completion_tokens:
        tokens = f"**Tokens:** {prompt_tokens:,} in / {completion_tokens:,} out"
        if reasoning_tokens:
            tokens += f" ({reasoning_tokens:,} reasoning)"
        parts.append(tokens)
    if has_cost:
        parts.append(f"**Cost:** ${cost:.4f}")
    if not parts:
        return ""
    return "\n\n---\n" + " · ".join(parts)

def session_path(session: str):
    if not re.fullmatch(r"[\w .-]+", session):
        raise ValueError("Invalid session name. Use only letters, numbers, spaces, dots, - and _")
    return Path("chats") / f"{session}.json"


def read_history(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text()
    return json.loads(text) if text else []


def load_history(session: str):
    path = session_path(session)
    if path.exists():
        return read_history(path)
    return []


def save_history(session: str, history: list):
    path = session_path(session)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def attach(item: dict):
    source = item["source"]
    if item["type"] == "file":
        if source.startswith("http"):
            return file(url=source)
        if Path(source).is_absolute():
            safe_path = validate_local_file_path(source)
            return file(data=safe_path.read_bytes(), filename=safe_path.name)
        return file(source)
    if not source.startswith(("http", "data:")):
        ext = Path(source).suffix.lower().replace('.', '')
        source = f"data:image/{ext};base64,{encode_image_to_base64(source)}"
    return image(image_url=source, detail=item.get("detail", "auto"))


def load_messages(history: list, system_prompt: str, sent: set, lost: set, room: int):
    sent = set(sent)
    messages = []
    for turn in reversed(history):
        parts = []
        for item in turn.get("attachments", []):
            source = item["source"]
            if source in sent:
                continue
            sent.add(source)
            try:
                part = None if source in lost else attach(item)
            except OSError:
                part = None
            if part is None or part.ByteSize() > room:
                part = f"[{Path(source).name[:80]} was attached here but can't be loaded anymore]"
            else:
                room -= part.ByteSize()
            parts.append(part)
        if turn["role"] == "user":
            messages.append(user(*parts, turn["content"]))
        elif turn["role"] == "assistant":
            if parts:
                messages.append(user(*parts, "(images from your reply)"))
            messages.append(assistant(turn["content"]))
        elif turn["role"] == "system" and not system_prompt:
            messages.append(system(turn["content"]))
    if system_prompt:
        messages.append(system(system_prompt))
    return messages[::-1]


async def sample_with_progress(chat, ctx):
    steps = 0
    async for response, chunk in chat.stream():
        for call in chunk.tool_calls:
            steps += 1
            await ctx.report_progress(steps, message=f"{call.function.name} {call.function.arguments}"[:200])
    return response


async def sample_with_history(client, prompt: str, session: str = None, system_prompt: str = None, attachments=(), ctx=None, **params):
    history = load_history(session) if session else []
    message = user(*[attach(item) for item in attachments], prompt)
    sent = {item["source"] for item in attachments}
    room = MAX_ATTACHMENTS - message.ByteSize()
    old = {item["source"] for turn in history for item in turn.get("attachments", [])}
    lost = set()
    while True:
        messages = load_messages(history, system_prompt, sent, lost, room)
        try:
            chat = client.chat.create(messages=[*messages, message], **params)
            if ctx:
                return await sample_with_progress(chat, ctx)
            return await chat.sample()
        except grpc.aio.AioRpcError as error:
            reason = error.details() or ""
            left = old - lost
            gone = {source for source in left if source in reason}
            if not gone and ("invalid_image" in reason or "File URL" in reason):
                gone = {source for source in left if source.startswith("http")} or left
            if not gone:
                raise
            lost |= gone


def save_turn(session: str, prompt: str, reply: str, system_prompt: str = None, attachments: list = None, generated: list = None):
    history = load_history(session)
    time = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    if system_prompt:
        history = [message for message in history if message["role"] != "system"]
        history.insert(0, {"role": "system", "content": system_prompt, "time": time})
    for role, content, items in (("user", prompt, attachments), ("assistant", reply, generated)):
        turn = {"role": role, "content": content, "time": time}
        if items:
            turn["attachments"] = items
        history.append(turn)
    save_history(session, history)


def build_params(**kwargs):
    result = {}
    for key, value in kwargs.items():
        if value:
            result[key] = value
    return result

def build_guidelines(guidelines):
    result = []
    for category, behavior in guidelines.items():
        result.append({"type": "policy", "category": category, "behavior": behavior})
    return result

def save_file(data: bytes, name: str, folder: str = "images"):
    Path(folder).mkdir(exist_ok=True)
    name = re.sub(r"[^\w.-]", "_", Path(name).name)
    first = path = Path(folder) / f"grok-{datetime.now():%Y%m%d-%H%M%S}-{name}"
    suffix = 2
    while path.exists():
        path = first.with_stem(f"{first.stem}-{suffix}")
        suffix += 1
    path.write_bytes(data)
    return path.resolve()


def save_generated_image(data: bytes, mime_type: str, index: int):
    ext = mime_type.removeprefix("image/") or "jpg"
    return save_file(data, f"{index}.{ext}")


async def download(url: str):
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as http:
        response = await http.get(url)
    return response.raise_for_status().content


def image_type(data: bytes):
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"


def show_pictures(files: list):
    pictures = [data for data in files if image_type(data)]
    while sum(map(len, pictures)) > MAX_PICTURES:
        pictures.pop()
    return [Image(data=data, format=image_type(data)) for data in pictures]


async def finish_image(img, index: int, image_format: str, save: bool):
    location, data = "" if image_format == "base64" else img.url, b""
    try:
        data = await download(location) if location else await img.image
        if save:
            mime_type = f"image/{image_type(data) or 'jpeg'}"
            location = f"`{save_generated_image(data, mime_type, index)}`"
    except (httpx.HTTPError, OSError) as error:
        location += f"\n\n**Error:** {type(error).__name__}: {error}"
    return location, data


def code_output(response):
    printed = []
    files = {}
    for output in response.tool_outputs:
        if not any(get_tool_call_type(call) == "code_execution_tool" for call in output.message.tool_calls):
            continue
        text = output.message.content
        try:
            run = json.loads(text)
            text = run["stdout"] + run["stderr"]
            if run.get("command_timed_out"):
                text += "\n[timed out]"
            for made in run.get("output_files") or []:
                files[made["file_path"]] = (made["file_name"], bytes(made["data"]))
        except (ValueError, TypeError, KeyError):
            pass
        if text.strip():
            printed.append(text.strip("\n"))

    result = []
    if printed:
        result.append("\n\n**Code Output(s):**")
        result += [f"```\n{text}\n```" for text in printed]
    if files:
        result.append("\n\n**Files:**")
    for name, data in files.values():
        try:
            result.append(f"- `{save_file(data, name)}`")
        except OSError as error:
            result.append(f"- {name} was not saved: {error}")
    return result, [data for name, data in files.values()]


async def wait_for_video(client, ctx, request_id: str):
    end = monotonic() + VIDEO_WAIT
    done = 0
    while monotonic() < end:
        result = await client.video.get(request_id)
        if result.status == deferred_pb2.DeferredStatus.DONE:
            return VideoResponse(result.response)
        if result.status == deferred_pb2.DeferredStatus.FAILED:
            error = result.response.error
            raise VideoGenerationError(error.code or "UNKNOWN", error.message or "no details given")
        if result.status == deferred_pb2.DeferredStatus.EXPIRED:
            raise RuntimeError(f"Video request {request_id} expired")
        if result.response.progress > done:
            done = result.response.progress
            await ctx.report_progress(done, total=100, message="Making the video")
        await asyncio.sleep(2)
    return None


async def finish_video(client, ctx, request_id: str, title: str, save: bool, show_usage: bool):
    video = await wait_for_video(client, ctx, request_id)
    if video is None:
        return f"The video isn't ready yet. Call `get_video` with request ID `{request_id}` to get it."

    result = f"## {title}\n\n\n**URL:** {video.url}\n\n\n**Duration:** {video.duration}s\n\n"
    if save:
        try:
            path = save_file(await download(video.url), "video.mp4", "videos")
            result += f"\n**Saved to:** `{path}`\n\n"
        except (httpx.HTTPError, OSError) as error:
            result += f"\n**Not saved:** {type(error).__name__}: {error}\n\n"
    return result + (usage_footer(video) if show_usage else "")


async def voice_request(path: str, **kwargs):
    async with httpx.AsyncClient(timeout=600) as http:
        response = await http.post(f"https://api.grok.com/v1/{path}", headers={"Authorization": f"Bearer {XAI_API_KEY}"}, **kwargs)
    if response.is_error:
        raise RuntimeError(f"{response.status_code}: {response.text}")
    return response
