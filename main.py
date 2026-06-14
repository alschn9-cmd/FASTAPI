import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Загружаем переменные из .env (локально). На Railway переменные берутся из Variables.
load_dotenv()

# Langflow config
LANGFLOW_URL = (os.getenv("LANGFLOW_URL") or "http://127.0.0.1:7860").rstrip("/")
LANGFLOW_FLOW_ID = os.getenv("LANGFLOW_FLOW_ID") or ""
LANGFLOW_API_KEY = os.getenv("LANGFLOW_API_KEY") or ""

LANGFLOW_INPUT_TYPE = os.getenv("LANGFLOW_INPUT_TYPE") or "chat"
LANGFLOW_OUTPUT_TYPE = os.getenv("LANGFLOW_OUTPUT_TYPE") or "chat"

# CORS config (для Lovable/браузера)
LOVEABLE_ORIGIN = os.getenv("LOVEABLE_ORIGIN") or ""  # например: https://happy-multiply-box.lovable.app
CORS_ALLOW_ALL = (os.getenv("CORS_ALLOW_ALL") or "").lower() in ("1", "true", "yes")

# Task storage config
TASK_TTL_HOURS = int(os.getenv("TASK_TTL_HOURS") or "24")
TASK_CLEANUP_INTERVAL_SECONDS = int(os.getenv("TASK_CLEANUP_INTERVAL_SECONDS") or "3600")

missing: List[str] = []
for k, v in [
    ("LANGFLOW_URL", LANGFLOW_URL),
    ("LANGFLOW_FLOW_ID", LANGFLOW_FLOW_ID),
    ("LANGFLOW_API_KEY", LANGFLOW_API_KEY),
]:
    if not v:
        missing.append(k)

if missing:
    raise RuntimeError(f"Missing required env vars: {', '.join(missing)}")

app = FastAPI(title="Langflow FastAPI Proxy")

# --- CORS ---
# В проде лучше строго разрешать только домен Lovable.
# Для быстрой отладки можно включить CORS_ALLOW_ALL=true
if CORS_ALLOW_ALL:
    allow_origins = ["*"]
else:
    allow_origins = [LOVEABLE_ORIGIN] if LOVEABLE_ORIGIN else []

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# --- HTTP client ---
# trust_env=False — игнорируем системные прокси (часто ломают локальные/railway вызовы)
timeout = httpx.Timeout(connect=10.0, read=120.0, write=120.0, pool=10.0)
client = httpx.AsyncClient(timeout=timeout, trust_env=False)

# --- Task storage ---
tasks: Dict[str, "TaskRecord"] = {}
tasks_lock = asyncio.Lock()
_cleanup_task: Optional[asyncio.Task[None]] = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TaskStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class GenerateRequest(BaseModel):
    input_value: str = Field(min_length=1)
    session_id: Optional[str] = None


class TaskCreateResponse(BaseModel):
    task_id: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatus
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class TaskRecord(BaseModel):
    task_id: str
    status: TaskStatus
    input_value: str
    session_id: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


@app.on_event("startup")
async def _startup() -> None:
    global _cleanup_task
    _cleanup_task = asyncio.create_task(_cleanup_loop())


@app.on_event("shutdown")
async def _shutdown() -> None:
    if _cleanup_task is not None:
        _cleanup_task.cancel()
        try:
            await _cleanup_task
        except asyncio.CancelledError:
            pass
    await client.aclose()


class MultiplyRequest(BaseModel):
    numbers: List[float] = Field(min_length=2)
    session_id: Optional[str] = None


def _extract_text_from_langflow(resp_json: Dict[str, Any]) -> Optional[str]:
    try:
        return resp_json["outputs"][0]["outputs"][0]["results"]["message"]["text"]
    except (KeyError, IndexError, TypeError):
        return None


def _make_auth_headers() -> List[Dict[str, str]]:
    # Langflow иногда ожидает один из двух вариантов авторизации
    return [
        {"Authorization": f"Bearer {LANGFLOW_API_KEY}"},
        {"x-api-key": LANGFLOW_API_KEY},
    ]


async def _run_langflow(input_value: str, session_id: str) -> Tuple[Dict[str, Any], str]:
    url = f"{LANGFLOW_URL}/api/v1/run/{LANGFLOW_FLOW_ID}"

    payload: Dict[str, Any] = {
        "input_value": input_value,
        "input_type": LANGFLOW_INPUT_TYPE,
        "output_type": LANGFLOW_OUTPUT_TYPE,
        "session_id": session_id,
        "tweaks": None,
    }

    last_status: Optional[int] = None
    last_text: Optional[str] = None

    for auth in _make_auth_headers():
        headers = {"Content-Type": "application/json", **auth}

        try:
            r = await client.post(url, json=payload, headers=headers)
            last_status = r.status_code
            last_text = r.text

            # если не подошёл способ авторизации — пробуем следующий
            if r.status_code in (401, 403):
                continue

            r.raise_for_status()
            return r.json(), ("bearer" if "Authorization" in auth else "x-api-key")

        except httpx.HTTPStatusError as e:
            # Langflow вернул 4xx/5xx — пробрасываем как есть
            raise HTTPException(
                status_code=e.response.status_code,
                detail=e.response.text,
            ) from e

        except httpx.ReadTimeout as e:
            raise HTTPException(
                status_code=502,
                detail=f"Langflow request error: ReadTimeout {repr(e)}",
            ) from e

        except httpx.RequestError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Langflow request error: {type(e).__name__} {repr(e)}",
            ) from e

    # если оба способа auth дали 401/403
    raise HTTPException(
        status_code=502,
        detail=(
            "Langflow auth failed (tried Bearer and x-api-key). "
            f"Last status={last_status}. Last response={last_text}"
        ),
    )


async def _cleanup_old_tasks() -> int:
    cutoff = _utcnow() - timedelta(hours=TASK_TTL_HOURS)
    removed = 0

    async with tasks_lock:
        expired_ids = [
            task_id
            for task_id, task in tasks.items()
            if task.updated_at < cutoff
        ]
        for task_id in expired_ids:
            del tasks[task_id]
            removed += 1

    return removed


async def _cleanup_loop() -> None:
    while True:
        try:
            await asyncio.sleep(TASK_CLEANUP_INTERVAL_SECONDS)
            await _cleanup_old_tasks()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Не даём фоновой очистке упасть и остановить приложение.
            continue


async def _process_generation(task_id: str) -> None:
    async with tasks_lock:
        task = tasks.get(task_id)
        if task is None:
            return
        task.status = TaskStatus.processing
        task.updated_at = _utcnow()
        input_value = task.input_value
        session_id = task.session_id

    try:
        resp_json, auth_used = await _run_langflow(
            input_value=input_value,
            session_id=session_id,
        )
        result = {
            "input": input_value,
            "auth_used": auth_used,
            "result_text": _extract_text_from_langflow(resp_json),
            "raw": resp_json,
        }

        async with tasks_lock:
            task = tasks.get(task_id)
            if task is None:
                return
            task.status = TaskStatus.completed
            task.result = result
            task.error = None
            task.updated_at = _utcnow()

    except HTTPException as exc:
        async with tasks_lock:
            task = tasks.get(task_id)
            if task is None:
                return
            task.status = TaskStatus.failed
            task.error = str(exc.detail)
            task.updated_at = _utcnow()

    except Exception as exc:
        async with tasks_lock:
            task = tasks.get(task_id)
            if task is None:
                return
            task.status = TaskStatus.failed
            task.error = f"{type(exc).__name__}: {exc}"
            task.updated_at = _utcnow()


def _task_to_status_response(task: TaskRecord) -> TaskStatusResponse:
    return TaskStatusResponse(
        task_id=task.task_id,
        status=task.status,
        result=task.result,
        error=task.error,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )


@app.get("/")
async def root() -> Dict[str, str]:
    return {"status": "up"}


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/multiply")
async def multiply(req: MultiplyRequest) -> Dict[str, Any]:
    input_value = " * ".join(str(x) for x in req.numbers)

    resp_json, auth_used = await _run_langflow(
        input_value=input_value,
        session_id=req.session_id or "multiply-session",
    )

    return {
        "input": input_value,
        "auth_used": auth_used,
        "result_text": _extract_text_from_langflow(resp_json),
        "raw": resp_json,
    }


@app.post("/generate", response_model=TaskCreateResponse)
async def generate(req: GenerateRequest) -> TaskCreateResponse:
    task_id = str(uuid.uuid4())
    now = _utcnow()

    task = TaskRecord(
        task_id=task_id,
        status=TaskStatus.pending,
        input_value=req.input_value,
        session_id=req.session_id or "generate-session",
        created_at=now,
        updated_at=now,
    )

    async with tasks_lock:
        tasks[task_id] = task

    asyncio.create_task(_process_generation(task_id))

    return TaskCreateResponse(task_id=task_id)


@app.get("/task/{task_id}/status", response_model=TaskStatusResponse)
async def get_task_status(task_id: str) -> TaskStatusResponse:
    async with tasks_lock:
        task = tasks.get(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    return _task_to_status_response(task)
