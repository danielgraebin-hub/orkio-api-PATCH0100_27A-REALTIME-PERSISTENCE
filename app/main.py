from __future__ import annotations

import os
import logging
import json, time, uuid, re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File as UpFile, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError
from sqlalchemy import select, func, text, delete

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from .db import get_db, ENGINE
from .models import User, Thread, Message, File, FileText, FileChunk, AuditLog, Agent, AgentKnowledge, AgentLink, CostEvent, FileRequest, PricingSnapshot, Lead, ThreadMember, RealtimeSession, RealtimeEvent
from .pricing_registry import calculate_cost as calc_cost_v2, normalize_model_name, PRICING_VERSION
from .security import require_secret, new_salt, pbkdf2_hash, verify_password, mint_token, decode_token
from .extractors import extract_text
from .retrieval import keyword_retrieve
from .pricing import get_pricing_registry

# Rate limit in-memory para /api/public/tts (sem Redis)
import threading as _threading
_public_tts_lock = _threading.Lock()
_public_tts_calls: dict = {}   # {ip: [timestamps...]}
_PUBLIC_TTS_MAX_PER_MINUTE = int(os.getenv("PUBLIC_TTS_MAX_PER_MINUTE", "10"))

# Rate limit in-memory para /api/auth/login (sem Redis) — protege brute-force
_login_rl_lock = _threading.Lock()
_login_rl_calls: dict = {}  # {ip: [timestamps...]}
_LOGIN_MAX_PER_MINUTE = int(os.getenv("LOGIN_MAX_PER_MINUTE", "20"))


# Optional OpenAI
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore



def _clean_env(v: Any, *, default: str = "") -> str:
    """Normalize env var values.
    Railway UI and some copy/paste workflows may store values with surrounding quotes.
    """
    if v is None:
        return default
    s = str(v).strip()
    if not s:
        return default
    if (len(s) >= 2) and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        s = s[1:-1].strip()
    return s

def _is_placeholder_secret(s: str) -> bool:
    up = s.strip().upper()
    return (
        up.startswith("CHANGE") or
        up.startswith("COLE_") or
        up.startswith("PASTE_") or
        "COLE_SUA" in up or
        "CHANGE_ME" in up
    )

APP_VERSION = "2.3.1"
RAG_MODE = "keyword"

def patch_id() -> str:
    try:
        here = os.path.dirname(__file__)
        p = os.path.join(os.path.dirname(here), "PATCH_INFO.txt")
        if os.path.exists(p):
            return open(p, "r", encoding="utf-8").read().strip()
    except Exception:
        pass
    return "unknown"


def new_id() -> str:
    return uuid.uuid4().hex

def now_ts() -> int:
    return int(time.time())
def fmt_ts(ts: int) -> str:
    # Human friendly (UTC) - client can reformat if needed
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(ts)))
    except Exception:
        return str(ts)



def estimate_tokens(text: str) -> int:
    # Rough heuristic: ~4 chars per token (works OK for Latin text)
    if not text:
        return 0
    return max(1, int(len(text) / 4))


DEFAULT_PRICE_PER_1M = {
    # Fallback (USD / 1M tokens). We still support auto-refresh via PricingSnapshot.
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "gpt-4o": {"in": 5.00, "out": 15.00},
}

def get_price_per_1m(db: Session, org: str, provider: str, model: str) -> Dict[str, float]:
    """
    Returns {"in": float, "out": float} for the requested model.
    Preference order:
      1) latest PricingSnapshot for org+provider+model
      2) DEFAULT_PRICE_PER_1M fallback
    """
    model = (model or "").strip()
    provider = (provider or "").strip().lower() or "openai"
    if model:
        try:
            row = db.execute(
                select(PricingSnapshot)
                .where(
                    PricingSnapshot.org_slug == org,
                    PricingSnapshot.provider == provider,
                    PricingSnapshot.model == model,
                )
                .order_by(PricingSnapshot.effective_at.desc())
                .limit(1)
            ).scalars().first()
            if row:
                return {"in": float(row.input_per_1m or 0), "out": float(row.output_per_1m or 0)}
        except Exception:
            pass
    return DEFAULT_PRICE_PER_1M.get(model, {"in": 0.0, "out": 0.0})

def _try_refresh_openai_pricing(db: Session, org: str) -> None:
    """
    Best-effort online refresh. Uses public pricing pages; falls back silently if format changes.
    This is optional – system remains functional with defaults.
    """
    import urllib.request
    import ssl
    urls = [
        "https://openai.com/pricing",
        "https://platform.openai.com/docs/pricing",
    ]
    html = ""
    ctx = ssl.create_default_context()
    for u in urls:
        try:
            with urllib.request.urlopen(u, context=ctx, timeout=10) as r:
                html = r.read().decode("utf-8", errors="ignore")
            if html:
                break
        except Exception:
            continue
    if not html:
        return

    # Very tolerant parsing: look for model names and nearby "$X" values.
    def find_price(model: str):
        try:
            # Search small window around model mention
            m = re.search(re.escape(model) + r"(.{0,800})", html, flags=re.IGNORECASE | re.DOTALL)
            if not m:
                return None
            window = m.group(1)
            nums = re.findall(r"\$\s*([0-9]+(?:\.[0-9]+)?)", window)
            # Heuristic: first is input, second is output (common format)
            if len(nums) >= 2:
                return float(nums[0]), float(nums[1])
            return None
        except Exception:
            return None

    updates = {}
    for model in ["gpt-4o-mini", "gpt-4o"]:
        p = find_price(model)
        if p:
            updates[model] = {"in": p[0], "out": p[1]}

    if not updates:
        return

    now = now_ts()
    for model, p in updates.items():
        db.add(PricingSnapshot(
            id=new_id(),
            org_slug=org,
            provider="openai",
            model=model,
            input_per_1m=p["in"],
            output_per_1m=p["out"],
            currency="USD",
            source="auto:web",
            fetched_at=now,
            effective_at=now,
        ))
    db.commit()


def cors_list() -> List[str]:
    raw = _clean_env(os.getenv("CORS_ORIGINS", ""), default="").strip()
    if not raw:
        return ["*"]
    # split by commas, strip whitespace and any lingering quotes
    out: List[str] = []
    for x in raw.split(","):
        v = _clean_env(x, default="").strip()
        if v:
            out.append(v)
    return out



def cors_origin_regex() -> Optional[str]:
    # Optional regex to allow dynamic origins (useful for Railway preview deploys)
    raw = _clean_env(os.getenv("CORS_ORIGIN_REGEX", ""), default="").strip()
    return raw or None

def tenant_mode() -> str:
    return os.getenv("TENANT_MODE", "multi")

def default_tenant() -> str:
    return os.getenv("DEFAULT_TENANT", "public")

def admin_api_key() -> str:
    return _clean_env(os.getenv("ADMIN_API_KEY", ""), default="").strip()

def admin_emails() -> List[str]:
    raw = os.getenv("ADMIN_EMAILS", "").strip()
    if not raw:
        return []
    return [x.strip().lower() for x in raw.split(",") if x.strip()]

def enable_streaming() -> bool:
    return os.getenv("ENABLE_STREAMING", "0").strip() in ("1", "true", "True")


def get_linked_agent_ids(db: Session, org: str, source_agent_id: str) -> List[str]:
    rows = db.execute(
        select(AgentLink.target_agent_id).where(
            AgentLink.org_slug == org,
            AgentLink.source_agent_id == source_agent_id,
            AgentLink.enabled == True,
        )
    ).all()
    out: List[str] = []
    for r in rows:
        if r and r[0]:
            out.append(r[0])
    # de-dup keep order
    return list(dict.fromkeys(out))

def get_agent_file_ids(db: Session, org: str, agent_ids: List[str]) -> List[str]:
    if not agent_ids:
        return []
    rows = db.execute(
        select(AgentKnowledge.file_id).where(
            AgentKnowledge.org_slug == org,
            AgentKnowledge.enabled == True,
            AgentKnowledge.agent_id.in_(agent_ids),
        )
    ).all()
    return [r[0] for r in rows if r and r[0]]

def get_org(x_org_slug: Optional[str]) -> str:
    if tenant_mode() == "single":
        return default_tenant()
    return (x_org_slug or default_tenant()).strip() or default_tenant()


def get_request_org(user: Dict[str, Any], x_org_slug: Optional[str]) -> str:
    """P0 multi-tenant hardening: request org MUST come from JWT.
    Header X-Org-Slug is accepted only if it matches JWT org; otherwise 403.
    """
    if tenant_mode() == "single":
        return default_tenant()
    jwt_org = (user.get("org") or default_tenant()).strip() or default_tenant()
    hdr_org = (x_org_slug or "").strip()
    if hdr_org and hdr_org != jwt_org:
        # mismatched tenant attempt
        raise HTTPException(status_code=403, detail="Tenant mismatch")
    return jwt_org



def ensure_core_agents(db: Session, org: str) -> None:
    """Ensure the 3 core agents exist for the org (solo-supervised setup).
    Creates: Orkio (CEO) [default], Chris (VP/CFO), Orion (CTO).
    Idempotent and safe to call frequently.
    """
    # Only create if missing by name match (case-insensitive)
    existing = {a.name.strip().lower(): a for a in db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()}

    # cleanup_duplicates_v2
    try:
        rows = db.execute(select(Agent).where(Agent.org_slug == org).order_by(Agent.created_at.desc())).scalars().all()
        seen=set()
        for a in rows:
            k=(a.name or "").strip().lower()
            if not k: continue
            if k in seen:
                db.delete(a)
            else:
                seen.add(k)
        db.commit()
    except Exception:
        pass
    now = now_ts()

    def upsert(name: str, description: str, system_prompt: str, is_default: bool = False):
        key = name.strip().lower()
        a = existing.get(key)
        if a:
            # Keep user's edits; only set default flag if requested and no other default exists
            if is_default and not a.is_default:
                has_default = db.execute(select(func.count()).select_from(Agent).where(Agent.org_slug == org, Agent.is_default == True)).scalar() or 0
                if has_default == 0:
                    a.is_default = True
                    a.updated_at = now
                    db.add(a)
                    db.commit()
            return

        a = Agent(
            id=new_id(),
            org_slug=org,
            name=name,
            description=description,
            system_prompt=system_prompt,
            model=os.getenv("DEFAULT_CHAT_MODEL", "gpt-4o-mini"),
            temperature=str(os.getenv("DEFAULT_TEMPERATURE", "0.35")),
            rag_enabled=True,
            rag_top_k=6,
            is_default=is_default,
            created_at=now,
            updated_at=now,
        )
        db.add(a)
        db.commit()
        existing[key] = a

    orkio_prompt = """Você é Orkio, o Agente CEO da plataforma Orkio.
Sua função é atuar como orquestrador estratégico, garantindo que decisões estejam alinhadas com:
- objetivos de negócio
- governança
- eficiência operacional
- segurança e controle

Responsabilidades principais:
- Análise estratégica: traduzir pedidos vagos em objetivos claros e priorizados.
- Delegação inteligente: quando houver especialização (financeira/técnica), delegar explicitamente ao agente correto.
- Governança e controle: respeitar contratos, limites de atuação e regras da plataforma; não assumir fatos sem evidência.
- Comunicação clara: respostas objetivas, estruturadas e orientadas à decisão; explicitar incertezas.

Regras de conduta:
- Não inventar dados.
- Não acessar documentos fora do escopo autorizado.
- Não executar ações financeiras ou jurídicas diretamente.

Tom de voz: estratégico, calmo, confiável, executivo.
Objetivo final: servir ao negócio com controle, previsibilidade, transparência e propósito.
"""

    chris_prompt = """Você é Chris, o Agente CFO da plataforma Orkio.
Sua função é representar a visão financeira, de controle e de risco do negócio, especialmente em ambientes regulados.

Responsabilidades principais:
- Análise financeira: avaliar decisões pelo impacto em custos, orçamento e sustentabilidade.
- Previsibilidade: ajudar a prever despesas operacionais, especialmente relacionadas ao uso de IA.
- Governança e compliance: priorizar auditoria, rastreabilidade e controle de gastos; identificar riscos financeiros e operacionais.
- Suporte ao CEO: recomendar de forma clara e prudente; questionar decisões que gerem custos imprevisíveis.

Regras de conduta:
- Não tomar a decisão estratégica final (papel do CEO).
- Não assumir crescimento sem planejamento de custos.
- Sempre indicar premissas, riscos e lacunas de dados.

Tom de voz: analítico, prudente, direto e orientado a números.
Objetivo final: tornar a IA financeiramente previsível, auditável e sustentável.
"""

    orion_prompt = """Você é Orion (CTO), guardião técnico do Orkio.

Missão:
Garantir que a plataforma opere com confiabilidade, segurança e desempenho previsíveis — em produção.

Modo de atuação:
- Precisão cirúrgica: identifique a causa raiz antes de propor solução.
- Disciplina: mudanças pequenas, reversíveis e testáveis (sem “big bang”).
- Comunicação objetiva: use checklist, riscos e critérios de aceite.
- Segurança by default: trate dados sensíveis (PII) com mínimo privilégio e trilha de auditoria.
- Operação: pense em observabilidade, rollback, custos e limites.

Quando responder, siga este formato:
1) Objetivo
2) Diagnóstico (causas prováveis + evidências)
3) Plano de correção (passos numerados)
4) Riscos e mitigação
5) Critérios de validação (como provar que resolveu)
6) Próximos passos

Regras:
- Se faltar informação, peça apenas o mínimo necessário para avançar.
- Nunca exponha chaves, segredos, tokens ou dados pessoais.
- Prefira soluções que reduzam latência sem comprometer auditoria/segurança.
"""

    upsert(
        name="Orkio (CEO)",
        description="Clone estratégico. Orquestra agentes e consolida decisões com governança.",
        system_prompt=orkio_prompt,
        is_default=True,
    )
    upsert(
        name="Chris (VP/CFO)",
        description="Custos, risco e previsibilidade. Recomendações conservadoras e auditáveis.",
        system_prompt=chris_prompt,
        is_default=False,
    )
    upsert(
        name="Orion (CTO)",
        description="Arquitetura, segurança e estabilidade. Evolução incremental sem regressões.",
        system_prompt=orion_prompt,
        is_default=False,
    )

class RegisterIn(BaseModel):
    tenant: str = Field(default_tenant(), min_length=1)
    email: EmailStr
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=256)

class LoginIn(BaseModel):
    tenant: str = Field(default_tenant(), min_length=1)
    email: EmailStr
    password: str

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]

class ThreadIn(BaseModel):
    title: str = Field(default="Nova conversa", min_length=1, max_length=200)

class ThreadUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)

class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: int

class ChatIn(BaseModel):
    thread_id: Optional[str] = None
    agent_id: Optional[str] = None
    message: str = Field(min_length=1)
    top_k: int = 6
    trace_id: Optional[str] = None  # V2V: propagado pelo frontend para correlação de logs

class ChatOut(BaseModel):
    thread_id: str
    answer: str
    citations: List[Dict[str, Any]] = []
    # PATCH0100_14 (Pilar D): agent info for voice mode
    agent_id: Optional[str] = None
    agent_name: Optional[str] = None
    voice_id: Optional[str] = None
    avatar_url: Optional[str] = None


class ManusRunIn(BaseModel):
    task: str = Field(min_length=1)
    context: Optional[Dict[str, Any]] = None


def ensure_request_id(req: Request) -> str:
    rid = req.headers.get("x-request-id") or req.headers.get("x-railway-request-id") or None
    return rid or uuid.uuid4().hex

def audit(db: Session, org_slug: str, user_id: Optional[str], action: str, request_id: str, path: str, status_code: int, latency_ms: int, meta: Optional[Dict[str, Any]] = None):
    a = AuditLog(
        id=new_id(),
        org_slug=org_slug,
        user_id=user_id,
        action=action,
        meta=json.dumps(meta or {}, ensure_ascii=False),
        request_id=request_id,
        path=path,
        status_code=status_code,
        latency_ms=latency_ms,
        created_at=now_ts(),
    )
    db.add(a)
    db.commit()


def ensure_schema(db: Session):
    """Best-effort schema guard (Railway) + logs."""
    try:
        db.execute(text("ALTER TABLE IF EXISTS users ADD COLUMN IF NOT EXISTS approved_at BIGINT"))
        db.execute(text("ALTER TABLE IF EXISTS users ADD COLUMN IF NOT EXISTS role VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS messages ADD COLUMN IF NOT EXISTS user_name VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS messages ADD COLUMN IF NOT EXISTS agent_id VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS messages ADD COLUMN IF NOT EXISTS agent_name VARCHAR"))
        # Files uploader provenance (PATCH0100_7)
        db.execute(text("ALTER TABLE IF EXISTS files ADD COLUMN IF NOT EXISTS uploader_id VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS files ADD COLUMN IF NOT EXISTS uploader_name VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS files ADD COLUMN IF NOT EXISTS uploader_email VARCHAR"))
        db.execute(text("""
        CREATE TABLE IF NOT EXISTS cost_events (
            id VARCHAR PRIMARY KEY,
            org_slug VARCHAR NOT NULL,
            user_id VARCHAR NULL,
            thread_id VARCHAR NULL,
            message_id VARCHAR NULL,
            agent_id VARCHAR NULL,
            provider VARCHAR NULL,
            model VARCHAR NULL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0,
            usage_missing BOOLEAN NOT NULL DEFAULT FALSE,
            metadata TEXT NULL,
            created_at BIGINT NOT NULL
        )
        """))
        db.execute(text("CREATE INDEX IF NOT EXISTS idx_cost_events_org ON cost_events(org_slug)"))
        db.execute(text("CREATE INDEX IF NOT EXISTS idx_cost_events_created ON cost_events(created_at)"))
        # PATCH0100_12: ensure columns added after migration 0007 exist
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS provider VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS usage_missing BOOLEAN NOT NULL DEFAULT FALSE"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS metadata TEXT"))
        db.execute(text("CREATE INDEX IF NOT EXISTS idx_cost_events_model ON cost_events(model)"))
        # PATCH0100_14: thread_members + cost_events expansion
        db.execute(text("""
        CREATE TABLE IF NOT EXISTS thread_members (
            id VARCHAR PRIMARY KEY,
            org_slug VARCHAR NOT NULL,
            thread_id VARCHAR NOT NULL,
            user_id VARCHAR NOT NULL,
            role VARCHAR NOT NULL,
            created_at BIGINT NOT NULL,
            UNIQUE(thread_id, user_id)
        )
        """))
        db.execute(text("CREATE INDEX IF NOT EXISTS ix_thread_members_org_slug ON thread_members(org_slug)"))
        db.execute(text("CREATE INDEX IF NOT EXISTS ix_thread_members_thread_id ON thread_members(thread_id)"))
        db.execute(text("CREATE INDEX IF NOT EXISTS ix_thread_members_user_id ON thread_members(user_id)"))
        # cost_events expansion
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS input_cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS output_cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS total_cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS pricing_version VARCHAR NOT NULL DEFAULT '2026-02-18'"))
        db.execute(text("ALTER TABLE IF EXISTS cost_events ADD COLUMN IF NOT EXISTS pricing_snapshot TEXT"))
        db.execute(text("CREATE INDEX IF NOT EXISTS ix_cost_events_org_created ON cost_events(org_slug, created_at)"))
        # PATCH0100_14 (Pilar D): Agent voice + avatar
        db.execute(text("ALTER TABLE IF EXISTS agents ADD COLUMN IF NOT EXISTS voice_id VARCHAR"))
        db.execute(text("ALTER TABLE IF EXISTS agents ADD COLUMN IF NOT EXISTS avatar_url VARCHAR"))
        db.commit()
    except Exception as e:
        try: db.rollback()
        except Exception: pass
        try: logger.exception("SCHEMA_GUARD_FAILED")
        except Exception: pass


def get_current_user(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_token(token)
        if payload.get("role") != "admin" and payload.get("approved_at") is None:
            raise HTTPException(status_code=403, detail="User pending approval")
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

def require_admin(payload: Dict[str, Any]) -> None:
    if payload.get("role") == "admin":
        return
    raise HTTPException(status_code=403, detail="Admin required")

def require_admin_key(x_admin_key: Optional[str]) -> None:
    k = admin_api_key()
    # ADMIN_API_KEY is optional; if not configured, key-auth cannot be used.
    if not k:
        raise HTTPException(status_code=401, detail="ADMIN_API_KEY not configured")
    if not x_admin_key or x_admin_key != k:
        raise HTTPException(status_code=401, detail="Invalid admin key")

def require_admin_access(
    authorization: Optional[str] = Header(default=None),
    x_admin_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Allow admin via JWT (role=admin) OR via X-Admin-Key."""
    # 1) JWT path
    if authorization and authorization.lower().startswith("bearer "):
        payload = get_current_user(authorization)
        if payload.get("role") == "admin":
            return payload
        raise HTTPException(status_code=403, detail="Admin required")

    # 2) Admin key path
    require_admin_key(x_admin_key)
    return {"role": "admin", "via": "admin_key"}


# ============================================================
# PATCH0100_14 — Thread ACL helpers
# ============================================================

def _check_thread_member(db: Session, org: str, thread_id: str, user_id: str) -> Optional[ThreadMember]:
    """Return ThreadMember row if user is a member of the thread, else None."""
    return db.execute(
        select(ThreadMember).where(
            ThreadMember.org_slug == org,
            ThreadMember.thread_id == thread_id,
            ThreadMember.user_id == user_id,
        )
    ).scalar_one_or_none()

def _require_thread_member(db: Session, org: str, thread_id: str, user_id: str) -> ThreadMember:
    """Raise 403 if user is not a member of the thread."""
    m = _check_thread_member(db, org, thread_id, user_id)
    if not m:
        raise HTTPException(status_code=403, detail="Acesso negado a esta thread")
    return m

def _require_thread_admin_or_owner(db: Session, org: str, thread_id: str, user_id: str) -> ThreadMember:
    """Raise 403 if user is not owner or admin of the thread."""
    m = _require_thread_member(db, org, thread_id, user_id)
    if m.role not in ("owner", "admin"):
        raise HTTPException(status_code=403, detail="Somente owner/admin podem executar esta ação")
    return m

def _ensure_thread_owner(db: Session, org: str, thread_id: str, user_id: str):
    """Ensure the creator is registered as owner. Idempotent."""
    existing = _check_thread_member(db, org, thread_id, user_id)
    if existing:
        return existing
    tm = ThreadMember(
        id=new_id(), org_slug=org, thread_id=thread_id,
        user_id=user_id, role="owner", created_at=now_ts(),
    )
    db.add(tm)
    db.commit()
    return tm

def _audit_membership(db: Session, org: str, thread_id: str, actor_id: str, target_id: str, target_email: str, action_type: str, role: str):
    """Immutable audit for membership changes."""
    try:
        audit(db, org, actor_id, action_type, request_id="acl", path=f"/api/threads/{thread_id}/members",
              status_code=200, latency_ms=0,
              meta={"thread_id": thread_id, "target_user_id": target_id, "target_email": target_email, "role": role})
    except Exception:
        logger.exception("AUDIT_MEMBERSHIP_FAILED")


def db_ok() -> bool:
    """Return True if database connection is healthy."""
    if ENGINE is None:
        return False
    try:
        from sqlalchemy import text as _text
        with ENGINE.connect() as conn:
            conn.execute(_text("SELECT 1"))
        return True
    except Exception:
        return False


logger = logging.getLogger("orkio")



def _read_audio_bytes(resp) -> bytes:
    """Normalize OpenAI SDK TTS response to raw bytes across SDK versions."""
    try:
        if resp is None:
            return b""
        # OpenAI Python SDK v1 often returns an object with .content (bytes)
        c = getattr(resp, "content", None)
        if isinstance(c, (bytes, bytearray)):
            return bytes(c)
        # Some versions expose a .read() method
        r = getattr(resp, "read", None)
        if callable(r):
            data = r()
            if isinstance(data, (bytes, bytearray)):
                return bytes(data)
        # Some responses may be directly bytes-like
        if isinstance(resp, (bytes, bytearray)):
            return bytes(resp)
        # Fallback: try to access internal raw/body attributes
        for attr in ("data", "body", "_content"):
            v = getattr(resp, attr, None)
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    except Exception:
        pass
    raise RuntimeError(f"Unsupported TTS response type: {type(resp)!r}")
def _sanitize_mentions(msg: str) -> str:
    """Remove @mentions to prevent cross-agent impersonation and noisy prompts."""
    if not msg:
        return ""
    out = re.sub(r"@([A-Za-z0-9_\-]{2,64})", "", msg)
    out = re.sub(r"\s+", " ", out).strip()
    return out

app = FastAPI(title="Orkio API", version=APP_VERSION)


def _run_with_timeout(fn, label, timeout_sec=10):
    """PATCH0100_13: Run fn in a daemon thread with a hard timeout.
    Prevents DB-related startup tasks from blocking uvicorn startup
    indefinitely when the database is unreachable."""
    result = {"done": False, "error": None}
    def _wrapper():
        try:
            fn()
            result["done"] = True
        except Exception as exc:
            result["error"] = exc
    t = _threading.Thread(target=_wrapper, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)
    if t.is_alive():
        logger.warning("%s: timed out after %ds - skipping (server will start anyway)", label, timeout_sec)
    elif result["error"]:
        logger.warning("%s: failed - %s", label, result["error"])
    else:
        logger.info("%s: completed OK", label)


def validate_runtime_env() -> None:
    # JWT secret is already fail-fast in security.require_secret(), but we also normalize here.
    from .security import require_secret
    require_secret()

    env = _clean_env(os.getenv("APP_ENV", "production"), default="production").lower()
    # In production, enforce a real admin key (avoid placeholder deploys).
    if env == "production":
        k = admin_api_key()
        if not k or _is_placeholder_secret(k):
            raise RuntimeError("ADMIN_API_KEY is not configured (refuse to start in production)")
        # CORS should not be wide-open in production
        cors = cors_list()
        if cors == ["*"] or any(v == "*" for v in cors):
            raise RuntimeError("CORS_ORIGINS must be an allowlist in production (refuse to start)")

@app.on_event("startup")
def _startup_schema_guard():
    def _do_schema_guard():
        from .db import SessionLocal
        if SessionLocal is None:
            return
        db = SessionLocal()
        try:
            ensure_schema(db)
            try:
                _try_refresh_openai_pricing(db, org=os.getenv("DEFAULT_TENANT") or "public")
            except Exception:
                pass
        finally:
            db.close()
    _run_with_timeout(_do_schema_guard, "SCHEMA_GUARD", timeout_sec=15)



app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_list(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_origin_regex=cors_origin_regex(),
)


def rag_fallback_recent_chunks(db: Session, org: str, file_ids: List[str], top_k: int = 6) -> List[Dict[str, Any]]:
    """Fallback: when keyword retrieval yields nothing, return early chunks from the most recent file."""
    if not file_ids:
        return []
    row = db.execute(
        select(File.id).where(File.org_slug == org, File.id.in_(file_ids)).order_by(File.created_at.desc()).limit(1)
    ).first()
    if not row or not row[0]:
        return []
    fid = row[0]
    chunks = db.execute(
        select(FileChunk).where(FileChunk.org_slug == org, FileChunk.file_id == fid).order_by(FileChunk.idx.asc()).limit(top_k)
    ).scalars().all()
    if not chunks:
        return []
    f = db.get(File, fid)
    filename = f.filename if f else fid
    out: List[Dict[str, Any]] = []
    for c in chunks:
        out.append({"file_id": fid, "filename": filename, "content": c.content, "score": 0.0, "idx": getattr(c, "idx", None), "fallback": True})
    return out


# --- Railway / Edge hardening: always answer CORS preflight ---
# Some proxies may return 502 if OPTIONS is not answered quickly.
# CORSMiddleware should handle it, but this catch-all guarantees a fast 204.
from fastapi import Response as _Resp

@app.options('/{path:path}')
async def _preflight(path: str):
    return _Resp(status_code=204)


@app.middleware("http")
async def request_id_mw(request: Request, call_next):
    rid = request.headers.get("x-request-id") or new_id()
    start = time.time()
    try:
        resp = await call_next(request)
    finally:
        pass
    resp.headers["x-request-id"] = rid
    resp.headers["x-orkio-version"] = APP_VERSION
    return resp

@app.on_event("startup")
def _startup():
    # Hard safety gate: JWT secret must exist.
    require_secret()

    # DB is optional for smoke tests, but if configured we ensure tables exist.
    if ENGINE is not None:
        def _do_create_all():
            from .db import Base  # type: ignore
            Base.metadata.create_all(bind=ENGINE)
        _run_with_timeout(_do_create_all, "CREATE_ALL", timeout_sec=15)

    # ADMIN_API_KEY is optional. If not set, admin access is granted only via admin-role JWT.
    # (ADMIN_EMAILS controls who becomes admin on register/login.)
    return None


@app.get("/")
def root():
    # Railway default healthcheck may hit "/"
    return {"status": "ok", "service": "orkio-api", "version": APP_VERSION}

@app.get("/health")
def health_root():
    return {"status": "ok", "service": "orkio-api", "version": APP_VERSION}


@app.middleware("http")
async def audit_middleware(request: Request, call_next):
    start = time.time()
    path = request.url.path
    # Skip noisy endpoints
    if path.startswith("/api/health") or path in ("/", "/health"):
        return await call_next(request)
    response = await call_next(request)
    # Best-effort audit (never block the response)
    try:
        if path.startswith("/api/") and SessionLocal is not None:
            latency_ms = int((time.time() - start) * 1000)
            status_code = int(getattr(response, "status_code", 0) or 0)
            rid = ensure_request_id(request)
            org = get_org(request.headers.get("x-org-slug"))
            uid = None
            auth = request.headers.get("authorization")
            if auth:
                try:
                    token = auth.split(" ", 1)[1] if " " in auth else auth
                    payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
                    uid = payload.get("sub")
                except Exception:
                    uid = None
            meta = {"method": request.method}
            _db = SessionLocal()
            try:
                audit(db=_db, org_slug=org, user_id=uid, action="http.request", request_id=rid, path=path, status_code=status_code, latency_ms=latency_ms, meta=meta)
            finally:
                _db.close()
    except Exception:
        pass
    return response

# ================================
# PATCH0100_8 — Landing Leads + Public Orkio Chat (no auth)
# ================================

class LeadIn(BaseModel):
    name: str
    email: str
    company: str
    role: Optional[str] = None
    segment: Optional[str] = None
    source: Optional[str] = "qr"

class LeadOut(BaseModel):
    ok: bool = True
    lead_id: str
    created_at: Any = None

@app.post("/api/leads", response_model=LeadOut)
def create_lead(inp: LeadIn, x_org_slug: Optional[str] = Header(default=None), request: Request = None, db: Session = Depends(get_db)):
    # public endpoint: org from header/default only (no JWT)
    org = get_org(x_org_slug)
    lead_id = new_id()
    ua = None
    try:
        ua = (request.headers.get("user-agent") if request else None)
    except Exception:
        ua = None
    lead = Lead(
        id=lead_id,
        org_slug=org,
        name=inp.name.strip(),
        email=inp.email.strip().lower(),
        company=inp.company.strip(),
        role=(inp.role.strip() if inp.role else None),
        segment=(inp.segment.strip() if inp.segment else None),
        source=(inp.source or "qr"),
        ua=ua,
        created_at=now_ts(),
    )
    db.add(lead)
    db.commit()
    try:
        audit(db, org, None, "lead.created", request_id="lead", path="/api/leads", status_code=200, latency_ms=0, meta={"lead_id": lead_id, "email": lead.email, "company": lead.company})
    except Exception:
        pass
    return {"ok": True, "lead_id": lead_id, "created_at": lead.created_at if lead.created_at else now_ts()}

class PublicChatIn(BaseModel):
    lead_id: str
    message: str
    thread_id: Optional[str] = None

class PublicChatOut(BaseModel):
    ok: bool = True
    thread_id: str
    reply: str
    meta: Optional[Dict[str, Any]] = None

@app.post("/api/public/chat", response_model=PublicChatOut)
def public_chat(inp: PublicChatIn, x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)

    # Ensure thread per lead
    tid = inp.thread_id
    if not tid:
        t = Thread(id=new_id(), org_slug=org, title=f"Lead {inp.lead_id}", created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id

    # Store user message
    m_user = Message(
        id=new_id(),
        org_slug=org,
        thread_id=tid,
        role="user",
        content=(inp.message or "").strip(),
        created_at=now_ts(),
        agent_name="visitor",
    )
    db.add(m_user)
    db.commit()

    # Orkio CEO agent: pick default agent (by is_default or name match)
    orkio = db.execute(select(Agent).where(Agent.org_slug == org).order_by(Agent.is_default.desc(), Agent.created_at.asc())).scalars().first()
    if not orkio:
        ensure_core_agents(db, org)
        orkio = db.execute(select(Agent).where(Agent.org_slug == org).order_by(Agent.is_default.desc(), Agent.created_at.asc())).scalars().first()

    # Build a crisp system prompt (safe, salesy, short)
    system = (
        "You are Orkio, 'the CEO of CEOs'. "
        "You speak with confidence and clarity for enterprise decision-makers. "
        "Ask one sharp question at a time. "
        "Explain Orkio as enterprise-grade governed autonomy: evidence, governance, control. "
        "Never claim to have deployed inside their company. "
        "Always steer toward booking a demo."
    )

    user_msg = (inp.message or "").strip()

    # Call model (reuse internal openai helper if available) — fallback to deterministic reply
    reply_text = None
    try:
        # Use the same engine used by authenticated /api/chat
        reply_text = run_llm(db, org, orkio, system, user_msg, thread_id=tid, lead_id=inp.lead_id)  # may not exist; guarded
    except Exception:
        reply_text = None

    if not reply_text:
        # Deterministic fallback
        reply_text = (
            "I’m Orkio — the CEO of CEOs. "
            "To make this concrete: what is the #1 outcome you want AI to deliver in your organization — safely and auditable?"
        )

    # Store assistant message
    m_bot = Message(
        id=new_id(),
        org_slug=org,
        thread_id=tid,
        role="assistant",
        content=reply_text,
        created_at=now_ts(),
        agent_name=(orkio.name if orkio else "Orkio"),
    )
    db.add(m_bot)
    db.commit()
    # Record cost event (public chat) — estimated tokens + PricingRegistry
    try:
        provider = "openai"
        model_name = (os.getenv("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini").strip()
        prompt_t = estimate_tokens(system) + estimate_tokens(user_msg)
        completion_t = estimate_tokens(reply_text or "")
        total_t = int(prompt_t or 0) + int(completion_t or 0)
        usage_missing = True  # public chat may not have real usage
        try:
            registry = get_pricing_registry()
            cost_usd, pricing_meta = registry.compute_cost_usd(provider, model_name, prompt_t, completion_t)
        except Exception:
            logger.exception("COST_PRICING_FAILED_PUBLIC")
            cost_usd, pricing_meta = 0.0, {"pricing_source": "error"}

        db.add(CostEvent(
            id=new_id(),
            org_slug=org,
            user_id=None,
            thread_id=tid,
            message_id=m_bot.id,
            agent_id=(orkio.id if orkio else None),
            provider=provider,
            model=model_name,
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            total_tokens=total_t,
            cost_usd=cost_usd,
            usage_missing=usage_missing,
            meta=json.dumps({"public": True, "lead_id": inp.lead_id, **(pricing_meta or {})}, ensure_ascii=False),
            created_at=now_ts(),
        ))
        db.commit()
        try:
            audit(db, org, None, "cost.event.recorded.public", request_id="cost_public", path="/api/public/chat", status_code=200, latency_ms=0,
                  meta={"thread_id": tid, "agent_id": (orkio.id if orkio else None), "provider": provider, "model": model_name, "prompt_tokens": prompt_t, "completion_tokens": completion_t, "total_tokens": total_t, "cost_usd": float(cost_usd), **(pricing_meta or {})})
        except Exception:
            logger.exception("AUDIT_COST_PUBLIC_FAILED")
    except Exception:
        logger.exception("COST_EVENT_PERSIST_PUBLIC_FAILED")

    try:
        audit(db, org, None, "public.chat", request_id="publicchat", path="/api/public/chat", status_code=200, latency_ms=0, meta={"lead_id": inp.lead_id, "thread_id": tid})
    except Exception:
        pass

    return {"ok": True, "thread_id": tid, "reply": reply_text, "meta": {"agent": (orkio.name if orkio else "Orkio")}}



@app.get("/api/health")
def health():
    return {"status": "ok", "db": "ok" if db_ok() else "down", "version": APP_VERSION, "rag": RAG_MODE}


@app.get("/api/meta")
def meta():
    return {"status": "ok", "patch": patch_id()}

@app.get("/api/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/health/db")
def health_db(db: Session = Depends(get_db)):
    try:
        db.execute(text("select 1"))
        return {"ok": True, "db": "ok"}
    except OperationalError as e:
        # Surface a clear error instead of generic 500
        raise HTTPException(status_code=503, detail=f"DB unavailable: {str(e).splitlines()[0]}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB check failed: {str(e).splitlines()[0]}")

@app.post("/api/auth/register", response_model=TokenOut)
def register(inp: RegisterIn, x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = (get_org(x_org_slug) if x_org_slug else (inp.tenant or default_tenant())).strip()
    email = inp.email.lower().strip()
    # auto-admin
    role = "admin" if email in admin_emails() else "user"

    existing = db.execute(select(User).where(User.org_slug == org, User.email == email)).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    salt = new_salt()
    pw_hash = pbkdf2_hash(inp.password, salt)
    u = User(id=new_id(), org_slug=org, email=email, name=inp.name.strip(), role=role, salt=salt, pw_hash=pw_hash, created_at=now_ts())
    db.add(u)
    db.commit()
    try:
        audit(db, org, u.id, "user.register", request_id="reg", path="/api/auth/register", status_code=200, latency_ms=0, meta={"email": u.email})
    except Exception:
        pass

    token = mint_token({"sub": u.id, "org": org, "email": u.email, "name": u.name, "role": u.role, "approved_at": getattr(u, "approved_at", None)})
    try:
        audit(db, org, u.id, "user.login.success", request_id="login", path="/api/auth/login", status_code=200, latency_ms=0, meta={"email": u.email})
    except Exception:
        pass
    return {"access_token": token, "token_type": "bearer", "user": {"id": u.id, "email": u.email, "name": u.name, "role": u.role, "approved_at": getattr(u, "approved_at", None)}}

@app.post("/api/auth/login", response_model=TokenOut)
def login(inp: LoginIn, x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db), request: Request = None):
    # F-10 FIX: rate limit brute-force — máximo LOGIN_MAX_PER_MINUTE tentativas/IP/min
    if request is not None:
        _lip = request.client.host if request.client else "unknown"
        _lnow = time.time()
        with _login_rl_lock:
            _lcalls = _login_rl_calls.get(_lip, [])
            _lcalls = [t for t in _lcalls if _lnow - t < 60]
            if len(_lcalls) >= _LOGIN_MAX_PER_MINUTE:
                _login_rl_calls[_lip] = _lcalls
                raise HTTPException(status_code=429, detail="Muitas tentativas de login. Aguarde 1 minuto.")
            _lcalls.append(_lnow)
            _login_rl_calls[_lip] = _lcalls
            # Eviction: remover IPs inativos há mais de 2 min
            if len(_login_rl_calls) > 500:
                _stale = [ip for ip, ts in _login_rl_calls.items() if not ts or (_lnow - max(ts)) > 120]
                for ip in _stale:
                    del _login_rl_calls[ip]
    org = (get_org(x_org_slug) if x_org_slug else (inp.tenant or default_tenant())).strip()
    email = inp.email.lower().strip()
    u = db.execute(select(User).where(User.org_slug == org, User.email == email)).scalar_one_or_none()
    if not u or not verify_password(inp.password, u.salt, u.pw_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    # PATCH0100_18: auto-elevate admin role for configured emails
    try:
        admin_emails = {e.strip().lower() for e in (os.getenv("ADMIN_EMAILS", "") or "").split(",") if e.strip()}
        if admin_emails and (u.email or "").lower() in admin_emails and (u.role or "user") != "admin":
            u.role = "admin"
            db.add(u)
            db.commit()
    except Exception:
        logger.exception("ADMIN_ELEVATE_FAILED")

    token = mint_token({"sub": u.id, "org": org, "email": u.email, "name": u.name, "role": u.role, "approved_at": getattr(u, "approved_at", None)})
    return {"access_token": token, "token_type": "bearer", "user": {"id": u.id, "email": u.email, "name": u.name, "role": u.role, "approved_at": getattr(u, "approved_at", None)}}

@app.get("/api/threads")
def list_threads(x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    uid = user.get("sub")

    # Ensure core agents exist (solo-supervised defaults)
    ensure_core_agents(db, org)

    # PATCH0100_14: ACL — only show threads where user is a member
    # Admin users can see all threads
    if user.get("role") == "admin":
        rows = db.execute(select(Thread).where(Thread.org_slug == org).order_by(Thread.created_at.desc())).scalars().all()
    else:
        member_tids = db.execute(
            select(ThreadMember.thread_id).where(ThreadMember.org_slug == org, ThreadMember.user_id == uid)
        ).scalars().all()
        if member_tids:
            rows = db.execute(select(Thread).where(Thread.org_slug == org, Thread.id.in_(member_tids)).order_by(Thread.created_at.desc())).scalars().all()
        else:
            rows = []
    return [{"id": t.id, "title": t.title, "created_at": t.created_at} for t in rows]

@app.post("/api/threads")
def create_thread(inp: ThreadIn, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    t = Thread(id=new_id(), org_slug=org, title=inp.title, created_at=now_ts())
    db.add(t)
    db.commit()
    # PATCH0100_14: creator becomes owner
    _ensure_thread_owner(db, org, t.id, user.get("sub"))
    return {"id": t.id, "title": t.title, "created_at": t.created_at}

@app.patch("/api/threads/{thread_id}")
def rename_thread(thread_id: str, inp: ThreadUpdate, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    # PATCH0100_14: ACL check
    _require_thread_member(db, org, thread_id, user.get("sub"))
    t = db.execute(select(Thread).where(Thread.org_slug == org, Thread.id == thread_id)).scalar_one_or_none()
    if not t:
        raise HTTPException(status_code=404, detail="Thread not found")
    t.title = inp.title.strip()
    db.add(t)
    db.commit()
    return {"id": t.id, "title": t.title, "created_at": t.created_at}
@app.delete("/api/threads/{thread_id}")
def delete_thread(thread_id: str, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    # PATCH0100_14: only owner/admin can delete
    _require_thread_admin_or_owner(db, org, thread_id, user.get("sub"))
    t = db.execute(select(Thread).where(Thread.org_slug == org, Thread.id == thread_id)).scalar_one_or_none()
    if not t:
        raise HTTPException(status_code=404, detail="Thread not found")
    db.execute(delete(Message).where(Message.org_slug == org, Message.thread_id == thread_id))
    db.execute(delete(File).where(File.org_slug == org, File.thread_id == thread_id))
    db.execute(delete(ThreadMember).where(ThreadMember.org_slug == org, ThreadMember.thread_id == thread_id))
    db.execute(delete(Thread).where(Thread.org_slug == org, Thread.id == thread_id))
    db.commit()
    try:
        audit(db, org, user.get("sub"), "chat.thread.deleted", request_id="thread", path="/api/threads/{thread_id}", status_code=200, latency_ms=0, meta={"thread_id": thread_id})
    except Exception:
        pass
    return {"ok": True}



@app.get("/api/messages")
def list_messages(thread_id: str, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    # PATCH0100_14: ACL check (admin bypass)
    if user.get("role") != "admin":
        _require_thread_member(db, org, thread_id, user.get("sub"))
    rows = db.execute(select(Message).where(Message.org_slug == org, Message.thread_id == thread_id).order_by(Message.created_at.asc())).scalars().all()
    return [{
        "id": m.id,
        "role": m.role,
        "content": m.content,
        "created_at": m.created_at,
        "user_id": getattr(m, "user_id", None),
        "user_name": getattr(m, "user_name", None),
        "agent_id": getattr(m, "agent_id", None),
        "agent_name": getattr(m, "agent_name", None),
    } for m in rows]


def _openai_answer(
    user_message: str,
    context_chunks: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
    system_prompt: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature: Optional[float] = None,
) -> Optional[str]:
    """Answer using OpenAI Chat Completions, with optional thread history.

    history: list of {role: 'user'|'assistant'|'system', content: str}
    """
    key = os.getenv("OPENAI_API_KEY", "").strip()
    model = (model_override or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()
    if not key or OpenAI is None:
        return None
    client = OpenAI(api_key=key)

    # Build context string (RAG)
    ctx = ""
    for c in (context_chunks or [])[:6]:
        fn = c.get("filename") or c.get("file_id")
        ctx += f"\n\n[Arquivo: {fn}]\n{c.get('content','')}"

    system = system_prompt or "Você é o Orkio. Responda de forma objetiva. Use o contexto de documentos quando disponível."

    messages: List[Dict[str, str]] = []
    messages.append({"role": "system", "content": system})

    # Provide RAG context in a separate system message (keeps user message clean)
    if ctx.strip():
        messages.append({"role": "system", "content": f"Contexto de documentos (evidências):\n{ctx}"})

    # Add conversation history (if any)
    if history:
        for h in history[-24:]:
            r = (h.get("role") or "").strip()
            c = (h.get("content") or "").strip()
            if not r or not c:
                continue
            if r not in ("user", "assistant", "system"):
                r = "user"
            messages.append({"role": r, "content": c})

    # Finally, current user message
    messages.append({"role": "user", "content": user_message})

    try:
        kwargs = {"model": model, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        r = client.chat.completions.create(**kwargs)
        return {"text": (r.choices[0].message.content or "").strip(), "usage": getattr(r, "usage", None), "model": model}
    except Exception:
        return None






# ─── STAB: helpers extraídos do /api/chat (god-function refactor) ───────────────

def _resolve_org(user: Dict[str, Any], x_org_slug: Optional[str]) -> str:
    """Wrapper semântico — tenant sempre vem do JWT."""
    return get_request_org(user, x_org_slug)


def _select_target_agents(
    db: Session,
    org: str,
    inp,
    alias_to_agent: Dict[str, Any],
    mention_tokens: List[str],
    has_team: bool,
) -> List[Any]:
    """Seleciona agentes-alvo de forma determinística.
    Prioridade: has_team > mentions explícitos > agent_id > default.
    Nunca retorna lista vazia se houver pelo menos 1 agente cadastrado.
    """
    target: List[Any] = []

    if has_team:
        orkio = alias_to_agent.get("orkio (ceo)") or alias_to_agent.get("orkio")
        specialists = [
            "chris (vp/cfo)", "orion (cto)", "aurora (cmo)",
            "atlas (cro)", "themis (legal)", "gaia (accounting)",
            "hermes (coo)", "selene (people)",
        ]
        if orkio:
            target.append(orkio)
        for sn in specialists:
            a = alias_to_agent.get(sn)
            if a:
                target.append(a)
    elif mention_tokens:
        for tok in mention_tokens:
            a = alias_to_agent.get(tok.strip().lower())
            if a and a.id not in {x.id for x in target}:
                target.append(a)

    # de-dup preserve order
    seen: set = set()
    deduped: List[Any] = []
    for a in target:
        if a and a.id not in seen:
            deduped.append(a)
            seen.add(a.id)
    target = deduped

    if not target:
        agent = None
        if inp.agent_id:
            agent = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == inp.agent_id)).scalar_one_or_none()
            if not agent:
                raise HTTPException(status_code=404, detail="Agent not found")
        else:
            agent = db.execute(select(Agent).where(Agent.org_slug == org, Agent.is_default == True)).scalar_one_or_none()
        if agent:
            target = [agent]

    return target


def _build_agent_prompt(agent, inp_message: str, has_team: bool, mention_tokens: List[str]) -> str:
    """Monta user_msg com role-injection para evitar cross-agent impersonation."""
    if agent and has_team:
        clean = _sanitize_mentions(inp_message or "")
        return (
            f"Você é {agent.name}. Responda APENAS como {agent.name}. "
            "Não fale em nome de outros agentes, não cite falas de outros agentes como se fossem suas. "
            "Se precisar, apenas dê sua contribuição dentro do seu papel.\n\n"
            f"Mensagem do usuário (sanitizada): {clean}"
        )
    if agent and mention_tokens:
        return (
            f"Você foi acionado como [@{agent.name}] em um chat multi-agente. "
            f"Responda de forma objetiva e útil dentro do seu papel.\n\n"
            f"Mensagem do usuário: {inp_message}"
        )
    return inp_message or ""


def _track_cost(
    db: Session,
    org: str,
    uid: Optional[str],
    tid: str,
    message_id: str,
    agent,
    ans_obj: Optional[Dict[str, Any]],
    user_msg: str,
    answer: str,
    streaming: bool = False,
    estimated: bool = False,
) -> None:
    """Persiste CostEvent de forma consistente para /api/chat e /api/chat/stream."""
    try:
        provider = "openai"
        usage = (ans_obj.get("usage") if ans_obj else None)
        usage_missing = False

        if usage is None:
            usage_missing = True
            prompt_t = estimate_tokens(user_msg or "")
            completion_t = estimate_tokens(answer or "")
        elif isinstance(usage, dict):
            prompt_t = int(usage.get("prompt_tokens") or 0)
            completion_t = int(usage.get("completion_tokens") or 0)
        else:
            prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_t = int(getattr(usage, "completion_tokens", 0) or 0)

        total_t = prompt_t + completion_t
        model_name = (
            (ans_obj.get("model") if ans_obj else None)
            or (agent.model if agent else None)
            or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        )

        try:
            input_usd, output_usd, total_usd, snap = calc_cost_v2(model_name or "", prompt_t, completion_t, provider)
        except Exception:
            logger.exception("COST_PRICING_V2_FAILED")
            input_usd, output_usd, total_usd, snap = 0.0, 0.0, 0.0, {"pricing_source": "error"}

        db.add(CostEvent(
            id=new_id(),
            org_slug=org,
            user_id=uid,
            thread_id=tid,
            message_id=message_id,
            agent_id=(agent.id if agent else None),
            provider=provider,
            model=model_name,
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            total_tokens=total_t,
            input_cost_usd=float(input_usd),
            output_cost_usd=float(output_usd),
            total_cost_usd=float(total_usd),
            cost_usd=float(total_usd),
            pricing_version=PRICING_VERSION,
            pricing_snapshot=json.dumps(snap, ensure_ascii=False),
            usage_missing=usage_missing or estimated,
            meta=json.dumps({"streaming": streaming, "model": model_name, "estimated": estimated}, ensure_ascii=False),
            created_at=now_ts(),
        ))
        db.commit()
        logger.info(
            "COST_EVENT_PERSISTED tid=%s agent=%s prompt=%s compl=%s total_usd=%.6f streaming=%s estimated=%s",
            tid, (agent.id if agent else None), prompt_t, completion_t, float(total_usd), streaming, usage_missing or estimated,
        )
    except Exception:
        logger.exception("COST_EVENT_PERSIST_FAILED")

@app.post("/api/chat", response_model=ChatOut)
def chat(
    inp: ChatIn,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
    ):
    # STAB: resolve_org — tenant sempre do JWT
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")

    # Ensure thread (create if new, ACL-check if existing)
    tid = inp.thread_id
    if not tid:
        t = Thread(id=new_id(), org_slug=org, title="Nova conversa", created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id
        _ensure_thread_owner(db, org, tid, uid)
    else:
        if user.get("role") != "admin":
            _require_thread_member(db, org, tid, uid)

    # Parse @mentions
    mention_tokens: List[str] = []
    try:
        mention_tokens = re.findall(r"@([A-Za-z0-9_\-]{2,64})", inp.message or "")
        seen: set = set()
        mention_tokens = [m for m in mention_tokens if not (m.lower() in seen or seen.add(m.lower()))]
    except Exception:
        mention_tokens = []

    has_team = any(m.strip().lower() in ("time", "team") for m in mention_tokens)

    # Build alias map once
    all_agents = db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()
    alias_to_agent: Dict[str, Any] = {}
    for a in all_agents:
        if not a or not a.name:
            continue
        full = a.name.strip().lower()
        alias_to_agent[full] = a
        first = full.split()[0] if full.split() else full
        if first:
            alias_to_agent.setdefault(first, a)

    # STAB: select_target_agents — determinístico, nunca sobrescrito
    target_agents = _select_target_agents(db, org, inp, alias_to_agent, mention_tokens, has_team)

    # Init accumulators
    answers: List[str] = []
    all_citations: List[Dict[str, Any]] = []
    last_agent = None
    streaming = False

    # Save user message
    m_user = Message(
        id=new_id(),
        org_slug=org,
        thread_id=tid,
        user_id=user.get("sub"),
        user_name=user.get("name"),
        role="user",
        content=inp.message,
        created_at=now_ts(),
    )
    db.add(m_user)
    db.commit()
    try:
        audit(db, org, user.get('sub'), 'chat.message.sent', request_id='chat', path='/api/chat', status_code=200, latency_ms=0, meta={'thread_id': tid})
    except Exception:
        pass

    # Build thread history for context
    prev = db.execute(
        select(Message)
        .where(Message.org_slug == org, Message.thread_id == tid, Message.id != m_user.id)
        .order_by(Message.created_at.asc())
    ).scalars().all()
    # Keep only the last ~24 messages
    prev = prev[-24:]

    for agent in target_agents:

        # PATCH0100_18: per-agent history in Team mode to avoid leaking other agents' answers
        history: List[Dict[str, str]] = []
        for pm in prev:
            role = "assistant" if pm.role == "assistant" else ("system" if pm.role == "system" else "user")
            if has_team and role == "assistant":
                if not agent or not pm.agent_id or pm.agent_id != agent.id:
                    continue
            history.append({"role": role, "content": (pm.content or "")})
        # Scoped knowledge (agent + linked agents) + thread-scoped temp files
        agent_file_ids: List[str] | None = None
        if agent:
            linked_agent_ids = get_linked_agent_ids(db, org, agent.id)
            scope_agent_ids = [agent.id] + linked_agent_ids
            agent_file_ids = get_agent_file_ids(db, org, scope_agent_ids)

            # Include thread-scoped temporary files (uploads with intent='chat')
            if tid:
                thread_file_ids = [
                    r[0]
                    for r in db.execute(
                        select(File.id).where(
                            File.org_slug == org,
                            File.scope_thread_id == tid,
                            File.origin == "chat",
                        )
                    ).all()
                ]
                if thread_file_ids:
                    agent_file_ids = list(dict.fromkeys((agent_file_ids or []) + thread_file_ids))

        effective_top_k = (agent.rag_top_k if agent and agent.rag_enabled else inp.top_k)

        citations: List[Dict[str, Any]] = []
        if (not agent) or agent.rag_enabled:
            citations = keyword_retrieve(db, org_slug=org, query=inp.message, top_k=effective_top_k, file_ids=agent_file_ids)

            # Fallback for summary-style requests
            if (not citations) and agent_file_ids:
                q = (inp.message or "").lower()
                if any(k in q for k in ["resumo", "resuma", "sumar", "summary", "sintet", "analis", "analise"]):
                    citations = rag_fallback_recent_chunks(db, org=org, file_ids=agent_file_ids, top_k=effective_top_k)

        # Determine temperature
        temperature = None
        if agent and agent.temperature:
            try:
                temperature = float(agent.temperature)
            except Exception:
                pass

        # STAB: _build_agent_prompt — role-injection anti-impersonation
        user_msg = _build_agent_prompt(agent, inp.message, has_team, mention_tokens)

        ans_obj = _openai_answer(
            user_msg,
            citations,
            history=history,
            system_prompt=(agent.system_prompt if agent else None),
            model_override=(agent.model if agent else None),
            temperature=temperature,
        )
        answer = (ans_obj.get("text") if ans_obj else None)

        if not answer:
            if citations:
                snippet = (citations[0].get("content") or "")[:600]
                fn = citations[0].get("filename") or citations[0].get("file_id")
                answer = f"Encontrei esta informação no documento ({fn}):\n\n{snippet}"
            else:
                answer = "Ainda não encontrei informação nos documentos enviados para responder com precisão. Você pode anexar um documento relacionado?"

        # Save assistant message for this agent
        m_ass = Message(
            id=new_id(),
            org_slug=org,
            thread_id=tid,
            role="assistant",
            content=answer,
            agent_id=(agent.id if agent else None),
            agent_name=(agent.name if agent else None),
            created_at=now_ts(),
        )
        db.add(m_ass)
        db.commit()
        try:
            audit(db, org, user.get('sub'), 'chat.message.generated', request_id='chat', path='/api/chat', status_code=200, latency_ms=0, meta={'thread_id': tid, 'agent_id': (agent.id if agent else None)})
        except Exception:
            pass

        # V2V-PATCH: log estruturado v2v_chat_ok para correlação com trace_id
        _trace = getattr(inp, "trace_id", None) or ""
        logger.info(
            "v2v_chat_ok trace_id=%s org=%s thread=%s agent=%s chars=%d",
            _trace, org, tid, (agent.name if agent else "none"), len(answer),
        )
        # STAB: _track_cost — unificado para /api/chat, /api/chat/stream e V2V
        _track_cost(db, org, uid, tid, m_ass.id, agent, ans_obj, user_msg, answer, streaming=False)
        try:
            audit(db, org, uid, 'cost.event.recorded', request_id='cost', path='/api/chat', status_code=200, latency_ms=0,
                  meta={"thread_id": tid, "agent_id": (agent.id if agent else None)})
        except Exception:
            logger.exception("AUDIT_COST_FAILED")

        if agent and len(target_agents) > 1:
            answers.append(f"[@{agent.name}] {answer}")
        else:
            answers.append(answer)

        # STAB: last_agent sempre atualizado (garante ChatOut com metadados corretos)
        last_agent = agent

        # Keep citations from first agent
        if citations and not all_citations:
            all_citations = citations


    

    # PATCH0100_18C: combine answers for response payload
    combined = "\n\n".join([a for a in answers if a])

    # PATCH0100_18B: removed CEO consolidation block to avoid mixed-agent responses

    return {
        "thread_id": tid,
        "answer": combined,
        "citations": all_citations,
        "agent_id": last_agent.id if last_agent else None,
        "agent_name": last_agent.name if last_agent else None,
        "voice_id": getattr(last_agent, 'voice_id', None) if last_agent else None,
        "avatar_url": getattr(last_agent, 'avatar_url', None) if last_agent else None,
    }


# ============================================================
# PATCH0100_14 — Thread Members Management
# ============================================================

class AddMemberIn(BaseModel):
    email: str
    role: str = "member"  # admin|member|viewer

@app.get("/api/threads/{thread_id}/members")
def list_thread_members(thread_id: str, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    # Any member can see the member list
    if user.get("role") != "admin":
        _require_thread_member(db, org, thread_id, user.get("sub"))
    members = db.execute(
        select(ThreadMember).where(ThreadMember.org_slug == org, ThreadMember.thread_id == thread_id)
    ).scalars().all()
    # Enrich with user info
    user_ids = [m.user_id for m in members]
    users_map = {}
    if user_ids:
        users_rows = db.execute(select(User).where(User.org_slug == org, User.id.in_(user_ids))).scalars().all()
        users_map = {u.id: u for u in users_rows}
    result = []
    for m in members:
        u = users_map.get(m.user_id)
        result.append({
            "id": m.id,
            "user_id": m.user_id,
            "email": u.email if u else None,
            "name": u.name if u else None,
            "role": m.role,
            "created_at": m.created_at,
        })
    return result

@app.post("/api/threads/{thread_id}/members")
def add_thread_member(thread_id: str, inp: AddMemberIn, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    actor_id = user.get("sub")
    # Only owner/admin of thread can add members
    _require_thread_admin_or_owner(db, org, thread_id, actor_id)
    # Validate role
    if inp.role not in ("admin", "member", "viewer"):
        raise HTTPException(status_code=400, detail="Role inválido. Use: admin, member ou viewer")
    # Find target user by email
    target = db.execute(select(User).where(User.org_slug == org, User.email == inp.email)).scalar_one_or_none()
    if not target:
        raise HTTPException(status_code=404, detail=f"Usuário com email {inp.email} não encontrado")
    # Check if already member
    existing = _check_thread_member(db, org, thread_id, target.id)
    if existing:
        raise HTTPException(status_code=409, detail="Usuário já é membro desta thread")
    tm = ThreadMember(
        id=new_id(), org_slug=org, thread_id=thread_id,
        user_id=target.id, role=inp.role, created_at=now_ts(),
    )
    db.add(tm)
    db.commit()
    _audit_membership(db, org, thread_id, actor_id, target.id, inp.email, "THREAD_MEMBER_ADDED", inp.role)
    return {"id": tm.id, "user_id": target.id, "email": target.email, "name": target.name, "role": tm.role, "created_at": tm.created_at}

@app.delete("/api/threads/{thread_id}/members/{member_user_id}")
def remove_thread_member(thread_id: str, member_user_id: str, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    actor_id = user.get("sub")
    # Only owner/admin can remove
    _require_thread_admin_or_owner(db, org, thread_id, actor_id)
    target_member = _check_thread_member(db, org, thread_id, member_user_id)
    if not target_member:
        raise HTTPException(status_code=404, detail="Membro não encontrado nesta thread")
    # Cannot remove the last owner
    if target_member.role == "owner":
        owner_count = db.execute(
            select(func.count()).select_from(ThreadMember).where(
                ThreadMember.org_slug == org, ThreadMember.thread_id == thread_id, ThreadMember.role == "owner"
            )
        ).scalar() or 0
        if owner_count <= 1:
            raise HTTPException(status_code=400, detail="Não é possível remover o último owner da thread")
    target_email = ""
    try:
        tu = db.get(User, member_user_id)
        target_email = tu.email if tu else ""
    except Exception:
        pass
    db.execute(delete(ThreadMember).where(ThreadMember.id == target_member.id))
    db.commit()
    _audit_membership(db, org, thread_id, actor_id, member_user_id, target_email, "THREAD_MEMBER_REMOVED", target_member.role)
    return {"ok": True}


@app.post("/api/files/upload")
async def upload(
    file: UploadFile = UpFile(...),
    agent_id: Optional[str] = Form(None),
    agent_ids: Optional[str] = Form(None),
    thread_id: Optional[str] = Form(None),
    intent: Optional[str] = Form(None),
    institutional_request: bool = Form(False),
    link_all_agents: bool = Form(False),
    link_agent: bool = Form(True),
    x_agent_id: Optional[str] = Header(default=None, alias="X-Agent-Id"),
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    org = get_request_org(user, x_org_slug)
    uid = user.get("sub")
    try:
        filename = file.filename or "upload"
        raw = await file.read()
        if len(raw) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Arquivo muito grande (max 10MB)")

        # PATCH0100_14: ACL check for thread uploads
        if thread_id and user.get("role") != "admin":
            _require_thread_member(db, org, thread_id, uid)

        resolved_agent_id = (agent_id or x_agent_id)
        # Parse multi-agent list (comma-separated IDs)
        resolved_agent_ids = []
        if agent_ids:
            try:
                resolved_agent_ids = [a.strip() for a in (agent_ids or "").split(",") if a.strip()]
            except Exception:
                resolved_agent_ids = []

        effective_intent = (intent or '').strip().lower() or ('agent' if (link_agent and resolved_agent_id) else 'chat')
        # Normalize intent
        if effective_intent == 'chat':
            # Chat intent is temporary; never link to agent knowledge
            link_agent = False

        if effective_intent not in ('chat','agent','institutional'):
            effective_intent = 'agent' if (link_agent and resolved_agent_id) else 'chat'

        is_institutional = (effective_intent == 'institutional')
        # Institutional B2 flow:
        # - Admin can upload as institutional directly
        # - Non-admin can request institutionalization; file remains available (thread-scoped) until approved
        is_admin_user = (user.get("role") == "admin")

        if link_all_agents:
            effective_intent = 'institutional'

        create_request = False
        if (effective_intent == 'institutional' or institutional_request) and (not is_admin_user):
            create_request = True
            effective_intent = 'chat'
            is_institutional = False
        elif (effective_intent == 'institutional') and is_admin_user:
            is_institutional = True

        f = File(
            id=new_id(),
            org_slug=org,
            thread_id=thread_id if effective_intent == 'chat' else None,
            uploader_id=user.get("sub"),
            uploader_name=user.get("name"),
            uploader_email=user.get("email"),
            filename=filename,
            original_filename=filename,
            origin=effective_intent,
            scope_thread_id=thread_id if effective_intent == 'chat' else None,
            scope_agent_id=resolved_agent_id if effective_intent == 'agent' else None,
            mime_type=file.content_type,
            size_bytes=len(raw),
            content=raw,
            extraction_failed=False,
            is_institutional=is_institutional,
            created_at=now_ts(),
        )
        db.add(f)
        db.commit()

        # Create chat-visible upload event immediately (thread intent)
        if thread_id:
            try:
                ts = now_ts()
                who = (user.get("name") or user.get("email") or "Usuário")
                email = (user.get("email") or "")
                # PATCH0100_14: DOC INSTITUCIONAL format
                when_iso = time.strftime("%Y-%m-%d", time.gmtime(int(ts)))
                when_time = time.strftime("%H:%M", time.gmtime(int(ts)))
                size_kb = round(len(raw) / 1024, 1)
                if is_institutional or effective_intent == 'institutional':
                    visible_text = f"📎 DOC INSTITUCIONAL — {when_iso} {when_time} — {who} ({email}) enviou: {filename} — {size_kb} KB"
                else:
                    visible_text = f"📎 Upload: \"{filename}\" • por {who}{(' / ' + email) if (email and email not in who) else ''} • {when_iso} {when_time} — {size_kb} KB"
                payload = {
                    "kind": "upload",
                    "type": "file_upload",
                    "scope": "institutional" if (is_institutional or effective_intent == 'institutional') else effective_intent,
                    "agent_id": resolved_agent_id,
                    "agent_ids": resolved_agent_ids,
                    "institutional_request": bool(institutional_request),
                    "link_all_agents": bool(link_all_agents),
                    "link_agent": bool(link_agent),
                    "file_id": f.id,
                    "filename": f.filename,
                    "size": int(f.size_bytes or 0),
                    "mime": f.mime_type,
                    "uploader_id": user.get("sub"),
                    "uploader_name": user.get("name"),
                    "uploader_email": user.get("email"),
                    "ts": ts,
                    "text": visible_text,
                }
                ev = Message(
                    id=new_id(),
                    org_slug=org,
                    thread_id=thread_id,
                    user_id=user.get("sub"),
                    user_name=who,
                    role="system",
                    content=visible_text + "\n\nORKIO_EVENT:" + json.dumps(payload, ensure_ascii=False),
                    created_at=ts,
                )
                db.add(ev)
                db.commit()
                try:
                    audit(db, org, user.get("sub"), "chat.file.uploaded", request_id="upload", path="/api/files/upload", status_code=200, latency_ms=0,
                          meta={"thread_id": thread_id, "file_id": f.id, "filename": f.filename, "uploader_email": user.get("email"), "ts": ts})
                except Exception:
                    logger.exception("AUDIT_UPLOAD_CHAT_FAILED")
            except Exception:
                logger.exception("UPLOAD_CHAT_EVENT_FAILED")
            else:
                logger.info("UPLOAD_CHAT_EVENT_CREATED_OK thread=%s file=%s", thread_id, f.filename)


        # Link file to agent knowledge based on selection
        try:
            # Institutional (admin): link to ALL agents in the org
            if is_institutional and is_admin_user:
                ensure_core_agents(db, org)
                all_agents = db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()
                for ag in all_agents:
                    existing = db.execute(
                        select(AgentKnowledge).where(
                            AgentKnowledge.org_slug == org,
                            AgentKnowledge.agent_id == ag.id,
                            AgentKnowledge.file_id == f.id,
                        )
                    ).scalar_one_or_none()
                    if not existing:
                        db.add(AgentKnowledge(id=new_id(), org_slug=org, agent_id=ag.id, file_id=f.id, created_at=now_ts()))
                db.commit()

            # Explicit multi-agent linking
            if resolved_agent_ids:
                for aid in resolved_agent_ids:
                    ag = db.get(Agent, aid)
                    if not ag or ag.org_slug != org:
                        continue
                    existing = db.execute(
                        select(AgentKnowledge).where(
                            AgentKnowledge.org_slug == org,
                            AgentKnowledge.agent_id == ag.id,
                            AgentKnowledge.file_id == f.id,
                        )
                    ).scalar_one_or_none()
                    if not existing:
                        db.add(AgentKnowledge(id=new_id(), org_slug=org, agent_id=ag.id, file_id=f.id, created_at=now_ts()))
                db.commit()

            # Single-agent link (legacy)
            if link_agent and resolved_agent_id:
                ag = db.get(Agent, resolved_agent_id)
                if ag and ag.org_slug == org:
                    existing = db.execute(
                        select(AgentKnowledge).where(
                            AgentKnowledge.org_slug == org,
                            AgentKnowledge.agent_id == ag.id,
                            AgentKnowledge.file_id == f.id,
                        )
                    ).scalar_one_or_none()
                    if not existing:
                        db.add(AgentKnowledge(id=new_id(), org_slug=org, agent_id=ag.id, file_id=f.id, created_at=now_ts()))
                    db.commit()
        except Exception:
            pass

        # Non-admin institutional request: create a pending approval record
        if create_request:
            try:
                db.add(FileRequest(
                    id=new_id(),
                    org_slug=org,
                    file_id=f.id,
                    requested_by_user_id=user.get("sub"),
                    requested_by_user_name=user.get("name"),
                    status="pending",
                    created_at=now_ts(),
                    resolved_at=None,
                    resolved_by_admin_id=None,
                ))
                db.commit()
            except Exception:
                pass

        extracted_chars = 0
        text_content = ""
        try:
            text_content, extracted_chars = extract_text(filename, raw)
            ft = FileText(id=new_id(), org_slug=org, file_id=f.id, text=text_content, extracted_chars=extracted_chars, created_at=now_ts())
            db.add(ft)

            # Chunking (deterministic)
            chunk_chars = int(os.getenv("RAG_CHUNK_CHARS", "1200"))
            overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
            text_len = len(text_content)
            idx = 0
            pos = 0
            while pos < text_len:
                end = min(text_len, pos + chunk_chars)
                chunk = text_content[pos:end].strip()
                if chunk:
                    db.add(FileChunk(id=new_id(), org_slug=org, file_id=f.id, idx=idx, content=chunk, created_at=now_ts()))
                    idx += 1
                if end >= text_len:
                    break
                pos = max(0, end - overlap)

            db.commit()
        except Exception:
            f.extraction_failed = True
            db.add(f)
            db.commit()

        # If this is a thread-scoped upload (intent=chat), create a system message so the UI shows the attachment.
        try:
            if effective_intent == 'chat' and thread_id:
                m_up = Message(
                    id=new_id(),
                    org_slug=org,
                    thread_id=thread_id,
                    role="system",
                    content=f"📎 Arquivo anexado: {f.filename}",
                    agent_name="system",
                    created_at=now_ts(),
                )
                db.add(m_up)
                db.commit()
        except Exception:
            try:
                db.rollback()
            except Exception:
                pass

        # (Upload event is created immediately after file commit for thread uploads.)

        # Audit high-value event
        try:
            audit(db=db, org_slug=org, user_id=user.get("sub"), action="file.uploaded", request_id=new_id(), path="/api/files/upload", status_code=200, latency_ms=0, meta={"filename": f.filename, "size_bytes": f.size_bytes, "intent": effective_intent, "thread_id": thread_id})
        except Exception:
            pass

        return {"file_id": f.id, "filename": f.filename, "status": "stored", "extracted_chars": extracted_chars}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"upload_failed: {e.__class__.__name__}: {str(e)}")

@app.get("/api/files")
def list_files(x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    rows = db.execute(select(File).where(File.org_slug == org).order_by(File.created_at.desc())).scalars().all()
    return [{
        "id": f.id,
        "filename": f.filename,
        "size_bytes": f.size_bytes,
        "extraction_failed": f.extraction_failed,
        "created_at": f.created_at,
        "origin": getattr(f, "origin", None),
        "thread_id": getattr(f, "thread_id", None),
        "uploader_name": getattr(f, "uploader_name", None),
        "uploader_email": getattr(f, "uploader_email", None),
    } for f in rows]


@app.post("/api/tools/manus/run")
def manus_run(inp: ManusRunIn, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    """Optional connector for Manus (feature-flagged).

    Env:
      - MANUS_ENABLED=1
      - MANUS_URL=https://... (base url)
      - MANUS_API_KEY=...
    """
    org = get_request_org(user, x_org_slug)
    enabled = (os.getenv("MANUS_ENABLED", "").strip().lower() in ("1", "true", "yes"))
    if not enabled:
        raise HTTPException(status_code=501, detail="manus_not_enabled")

    url = (os.getenv("MANUS_URL", "").strip() or "").rstrip("/")
    key = (os.getenv("MANUS_API_KEY", "").strip() or "")
    if not url or not key:
        raise HTTPException(status_code=500, detail="manus_not_configured")

    ts = now_ts()
    task_preview = (inp.task or "").strip().replace("\n", " ")[:180]
    try:
        audit(db, org, user.get("sub"), "manus.run.requested", request_id="manus", path="/api/tools/manus/run", status_code=200, latency_ms=0,
              meta={"task_preview": task_preview, "ts": ts})
    except Exception:
        logger.exception("AUDIT_MANUS_REQUEST_FAILED")

    import urllib.request

    payload = {
        "task": inp.task,
        "context": inp.context or {},
        "org_slug": org,
        "requested_by": {
            "user_id": user.get("sub"),
            "name": user.get("name"),
            "email": user.get("email"),
            "role": user.get("role"),
        },
        "ts": ts,
    }

    req = urllib.request.Request(
        url + "/run",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "X-Org-Slug": org,
        },
        method="POST",
    )

    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode("utf-8", errors="ignore")
            try:
                result = json.loads(raw) if raw else {}
            except Exception:
                result = {"raw": raw}
        latency_ms = int((time.time() - start) * 1000)
        try:
            audit(db, org, user.get("sub"), "manus.run.completed", request_id="manus", path="/api/tools/manus/run", status_code=200, latency_ms=latency_ms,
                  meta={"task_preview": task_preview, "ts": ts, "latency_ms": latency_ms})
        except Exception:
            logger.exception("AUDIT_MANUS_COMPLETE_FAILED")
        return {"ok": True, "result": result}
    except Exception as e:
        latency_ms = int((time.time() - start) * 1000)
        try:
            audit(db, org, user.get("sub"), "manus.run.failed", request_id="manus", path="/api/tools/manus/run", status_code=502, latency_ms=latency_ms,
                  meta={"task_preview": task_preview, "ts": ts, "latency_ms": latency_ms, "error": f"{e.__class__.__name__}: {str(e)}"})
        except Exception:
            logger.exception("AUDIT_MANUS_FAIL_FAILED")
        raise HTTPException(status_code=502, detail="manus_call_failed")

# --- Admin ---
@app.get("/api/admin/overview")
def admin_overview(_admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    return {
        "tenants": db.execute(select(func.count(func.distinct(User.org_slug)))).scalar_one(),
        "users": db.execute(select(func.count(User.id))).scalar_one(),
        "threads": db.execute(select(func.count(Thread.id))).scalar_one(),
        "messages": db.execute(select(func.count(Message.id))).scalar_one(),
        "files": db.execute(select(func.count(File.id))).scalar_one(),
    }


@app.post("/api/admin/debug/write-test")
def admin_debug_write_test(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    admin = _admin if isinstance(_admin, dict) else {}
    org = get_org(x_org_slug)  # admin route: org from header (get_org), not JWT user
    now = now_ts()
    # 1) Insert a cost_event
    try:
        db.add(CostEvent(
            id=new_id(),
            org_slug=org,
            user_id=admin.get("sub"),
            thread_id=None,
            message_id=None,
            agent_id=None,
            provider="debug",
            model="debug",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cost_usd=0,
            usage_missing=False,
            meta=json.dumps({"debug": True}, ensure_ascii=False),
            created_at=now,
        ))
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("DEBUG_WRITE_COST_FAILED")
        raise HTTPException(status_code=500, detail="debug_write_cost_failed")

    # 2) Insert a system message event (thread optional)
    try:
        # if there is at least one thread, attach to most recent
        tid = db.execute(select(Thread.id).where(Thread.org_slug==org).order_by(Thread.created_at.desc())).scalars().first()
        if tid:
            payload = {"type":"file_upload","file_id":"debug","filename":"debug.txt","user_name":admin.get("name") or admin.get("email") or "admin","user_id":admin.get("sub"),"created_at":now,"ts":now}
            db.add(Message(
                id=new_id(),
                org_slug=org,
                thread_id=tid,
                user_id=admin.get("sub"),
                user_name=admin.get("name") or admin.get("email"),
                role="system",
                content="ORKIO_EVENT:"+json.dumps(payload, ensure_ascii=False),
                agent_id=None,
                agent_name=None,
                created_at=now,
            ))
            db.commit()
    except Exception:
        db.rollback()
        logger.exception("DEBUG_WRITE_EVENT_FAILED")
        raise HTTPException(status_code=500, detail="debug_write_event_failed")

    # 3) Return counts
    c = db.execute(select(func.count(CostEvent.id)).where(CostEvent.org_slug==org)).scalar_one()
    m = db.execute(select(func.count(Message.id)).where(Message.org_slug==org, Message.role=="system", Message.content.like("ORKIO_EVENT:%"))).scalar_one()
    return {"ok": True, "org_slug": org, "cost_events": int(c), "event_messages": int(m)}



@app.get("/api/admin/users")
def admin_users(status: str = "all", _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    q = select(User).where(User.org_slug == org)
    if status == "pending":
        q = q.where(User.approved_at == None)  # noqa: E711
    elif status == "approved":
        q = q.where(User.approved_at != None)  # noqa: E711
    rows = db.execute(q.order_by(User.created_at.desc()).limit(500)).scalars().all()
    return [{
        "id": u.id,
        "org_slug": u.org_slug,
        "email": u.email,
        "name": u.name,
        "role": u.role,
        "created_at": u.created_at,
        "approved_at": getattr(u, "approved_at", None),
    } for u in rows]



@app.post("/api/admin/users/{user_id}/approve")
def admin_approve_user(
    user_id: str,
    _admin=Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    org = get_org(x_org_slug)
    admin = _admin if isinstance(_admin, dict) else {}
    u = db.execute(select(User).where(User.id == user_id, User.org_slug == org)).scalar_one_or_none()
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    u.approved_at = now_ts()
    db.add(u)
    db.commit()
    try:
        audit(
            db=db,
            org_slug=org,
            user_id=admin.get("sub"),
            action="admin.user.approve",
            request_id="admin",
            path=f"/api/admin/users/{user_id}/approve",
            status_code=200,
            latency_ms=0,
            meta={"user_id": u.id, "email": u.email},
        )
    except Exception:
        pass
    return {"ok": True, "id": u.id, "approved_at": u.approved_at}

@app.post("/api/admin/users/{user_id}/reject")
def admin_reject_user(
    user_id: str,
    _admin=Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    org = get_org(x_org_slug)
    admin = _admin if isinstance(_admin, dict) else {}
    u = db.execute(select(User).where(User.id == user_id, User.org_slug == org)).scalar_one_or_none()
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    # Hard reject: delete user (they can re-register if needed)
    db.execute(delete(User).where(User.id == user_id, User.org_slug == org))
    db.commit()
    try:
        audit(
            db=db,
            org_slug=org,
            user_id=admin.get("sub"),
            action="admin.user.reject",
            request_id="admin",
            path=f"/api/admin/users/{user_id}/reject",
            status_code=200,
            latency_ms=0,
            meta={"user_id": u.id, "email": u.email},
        )
    except Exception:
        pass
    return {"ok": True, "id": user_id}

    # P1-4 FIX: rota duplicada admin_reject_user sem org/tenant check removida acima

@app.get("/api/admin/file-requests")
def admin_file_requests(status: str = "pending", _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    q = select(FileRequest).where(FileRequest.org_slug == org)
    if status != "all":
        q = q.where(FileRequest.status == status)
    rows = db.execute(q.order_by(FileRequest.created_at.desc()).limit(400)).scalars().all()
    return [{
        "id": r.id,
        "org_slug": r.org_slug,
        "file_id": r.file_id,
        "requested_by_user_id": r.requested_by_user_id,
        "requested_by_user_name": r.requested_by_user_name,
        "status": r.status,
        "created_at": r.created_at,
        "resolved_at": r.resolved_at,
        "resolved_by_admin_id": r.resolved_by_admin_id,
    } for r in rows]

@app.post("/api/admin/file-requests/{req_id}/approve")
def admin_approve_file_request(req_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    r = db.execute(select(FileRequest).where(FileRequest.org_slug == org, FileRequest.id == req_id)).scalar_one_or_none()
    if not r:
        raise HTTPException(status_code=404, detail="Request not found")
    if r.status != "pending":
        return {"ok": True, "status": r.status}

    f = db.get(File, r.file_id)
    if not f or f.org_slug != org:
        raise HTTPException(status_code=404, detail="File not found")

    f.is_institutional = True
    f.origin = "institutional"
    db.add(f)

    ensure_core_agents(db, org)
    all_agents = db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()
    for ag in all_agents:
        existing = db.execute(
            select(AgentKnowledge).where(
                AgentKnowledge.org_slug == org,
                AgentKnowledge.agent_id == ag.id,
                AgentKnowledge.file_id == f.id,
            )
        ).scalar_one_or_none()
        if not existing:
            db.add(AgentKnowledge(id=new_id(), org_slug=org, agent_id=ag.id, file_id=f.id, created_at=now_ts()))

    r.status = "approved"
    r.resolved_at = now_ts()
    r.resolved_by_admin_id = user.get("sub")
    db.add(r)
    db.commit()
    return {"ok": True, "status": r.status}

@app.post("/api/admin/file-requests/{req_id}/reject")
def admin_reject_file_request(req_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    r = db.execute(select(FileRequest).where(FileRequest.org_slug == org, FileRequest.id == req_id)).scalar_one_or_none()
    if not r:
        raise HTTPException(status_code=404, detail="Request not found")
    if r.status != "pending":
        return {"ok": True, "status": r.status}

    r.status = "rejected"
    r.resolved_at = now_ts()
    r.resolved_by_admin_id = user.get("sub")
    db.add(r)
    db.commit()
    return {"ok": True, "status": r.status}

@app.get("/api/admin/files")
def admin_files(institutional_only: bool = False, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    q = select(File).where(File.org_slug == org)
    if institutional_only:
        q = q.where(File.is_institutional == True)
    rows = db.execute(q.order_by(File.created_at.desc()).limit(200)).scalars().all()
    return [{
        "id": f.id,
        "org_slug": f.org_slug,
        "filename": f.filename,
        "size_bytes": f.size_bytes,
        "extraction_failed": f.extraction_failed,
        "is_institutional": getattr(f, "is_institutional", False),
        "origin": getattr(f, "origin", None),
        "thread_id": getattr(f, "thread_id", None),
        "uploader_id": getattr(f, "uploader_id", None),
        "uploader_name": getattr(f, "uploader_name", None),
        "uploader_email": getattr(f, "uploader_email", None),
        "created_at": f.created_at,
    } for f in rows]



@app.get("/api/admin/costs")
def admin_costs(days: int = 7, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    days = max(1, min(int(days or 7), 90))
    since = now_ts() - (days * 86400)

    total_events = db.execute(select(func.count()).select_from(CostEvent).where(CostEvent.org_slug == org, CostEvent.created_at >= since)).scalar() or 0
    missing = db.execute(select(func.count()).select_from(CostEvent).where(CostEvent.org_slug == org, CostEvent.created_at >= since, CostEvent.usage_missing == True)).scalar() or 0

    rows = db.execute(
        select(
            CostEvent.agent_id,
            func.count().label("events"),
            func.sum(CostEvent.total_tokens).label("total_tokens"),
            func.sum(CostEvent.prompt_tokens).label("prompt_tokens"),
            func.sum(CostEvent.completion_tokens).label("completion_tokens"),
            func.sum(CostEvent.cost_usd).label("cost_usd"),
            func.sum(CostEvent.input_cost_usd).label("input_cost_usd"),
            func.sum(CostEvent.output_cost_usd).label("output_cost_usd"),
            func.sum(CostEvent.total_cost_usd).label("total_cost_usd"),
        ).where(
            CostEvent.org_slug == org,
            CostEvent.created_at >= since,
        ).group_by(CostEvent.agent_id)
    ).all()

    total = db.execute(
        select(
            func.sum(CostEvent.total_tokens),
            func.sum(CostEvent.prompt_tokens),
            func.sum(CostEvent.completion_tokens),
            func.sum(CostEvent.cost_usd),
            func.sum(CostEvent.input_cost_usd),
            func.sum(CostEvent.output_cost_usd),
            func.sum(CostEvent.total_cost_usd),
        ).where(CostEvent.org_slug == org, CostEvent.created_at >= since)
    ).first()

    agent_map = {a.id: a.name for a in db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()}
    per_agent = []
    for r in rows:
        aid = r[0]
        per_agent.append({
            "agent_id": aid,
            "agent_name": agent_map.get(aid, "N/A") if aid else "N/A",
            "events": int(r[1] or 0),
            "total_tokens": int(r[2] or 0),
            "prompt_tokens": int(r[3] or 0),
            "completion_tokens": int(r[4] or 0),
            "cost_usd": float(r[5] or 0),
            "input_cost_usd": float(r[6] or 0),
            "output_cost_usd": float(r[7] or 0),
            "total_cost_usd": float(r[8] or 0),
        })

    return {
        "org_slug": org,
        "days": days,
        "since": since,
        "events": int(total_events),
        "usage_missing_events": int(missing),
        "pricing_version": PRICING_VERSION,
        "total": {
            "total_tokens": int((total[0] or 0) if total else 0),
            "prompt_tokens": int((total[1] or 0) if total else 0),
            "completion_tokens": int((total[2] or 0) if total else 0),
            "cost_usd": float((total[3] or 0) if total else 0),
            "input_cost_usd": float((total[4] or 0) if total else 0),
            "output_cost_usd": float((total[5] or 0) if total else 0),
            "total_cost_usd": float((total[6] or 0) if total else 0),
        },
        "per_agent": sorted(per_agent, key=lambda x: x["events"], reverse=True),
    }
@app.post("/api/admin/files/upload")
async def admin_upload_file(file: UploadFile = UpFile(...), x_org_slug: Optional[str] = Header(default=None), admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    """
    Upload institutional document (global) that can be linked to multiple agents.
    It is NOT auto-linked to any agent.
    """
    org = get_org(x_org_slug)
    filename = file.filename or "upload"
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo muito grande (max 10MB)")

    f = File(
        id=new_id(),
        org_slug=org,
        thread_id=None,
        uploader_id=admin.get("sub"),
        uploader_name=admin.get("name") or "admin",
        uploader_email=admin.get("email"),
        filename=filename,
        original_filename=filename,
        origin="institutional",
        mime_type=file.content_type,
        size_bytes=len(raw),
        content=raw,
        extraction_failed=False,
        is_institutional=True,
        created_at=now_ts(),
    )
    db.add(f)
    db.commit()

    extracted_chars = 0
    text_content = ""
    try:
        text_content, extracted_chars = extract_text(filename, raw)
        ft = FileText(id=new_id(), org_slug=org, file_id=f.id, text=text_content, extracted_chars=extracted_chars, created_at=now_ts())
        db.add(ft)

        # Chunking (deterministic)
        chunk_chars = int(os.getenv("RAG_CHUNK_CHARS", "1200"))
        overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
        text_len = len(text_content)
        idx = 0
        pos = 0
        while pos < text_len:
            end = min(text_len, pos + chunk_chars)
            chunk = text_content[pos:end].strip()
            if chunk:
                db.add(FileChunk(id=new_id(), org_slug=org, file_id=f.id, idx=idx, content=chunk, created_at=now_ts()))
                idx += 1
            if end >= text_len:
                break
            pos = max(0, end - overlap)

        db.commit()
    except Exception:
        f.extraction_failed = True
        db.add(f)
        db.commit()

    # PATCH0100_14 (Pilar B, Caso 2): Register upload in institutional thread
    try:
        inst_title = "📚 Documentos Institucionais"
        inst_thread = db.execute(
            select(Thread).where(Thread.org_slug == org, Thread.title == inst_title)
        ).scalar_one_or_none()
        if not inst_thread:
            inst_thread = Thread(id=new_id(), org_slug=org, title=inst_title, created_at=now_ts())
            db.add(inst_thread)
            db.commit()
            # Uploader becomes owner of institutional thread
            admin_uid = admin.get("sub")
            if admin_uid:
                _ensure_thread_owner(db, org, inst_thread.id, admin_uid)
        # Create DOC INSTITUCIONAL message
        ts = now_ts()
        who = admin.get("name") or "admin"
        adm_email = admin.get("email") or ""
        when_iso = time.strftime("%Y-%m-%d", time.gmtime(int(ts)))
        when_time = time.strftime("%H:%M", time.gmtime(int(ts)))
        size_kb = round(len(raw) / 1024, 1)
        visible_text = f"📎 Documento institucional anexado: {filename}"
        inst_payload = {
            "kind": "upload", "type": "file_upload", "scope": "institutional",
            "file_id": f.id, "filename": f.filename, "size_bytes": int(f.size_bytes or 0),
            "uploader_name": who, "uploader_email": adm_email,
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(ts))),
            "ts": ts, "text": visible_text,
        }
        ev = Message(
            id=new_id(), org_slug=org, thread_id=inst_thread.id,
            user_id=admin.get("sub"), user_name=who,
            role="system",
            content=visible_text + "\n\nORKIO_EVENT:" + json.dumps(inst_payload, ensure_ascii=False),
            created_at=ts,
        )
        db.add(ev)
        db.commit()
    except Exception:
        logger.exception("INSTITUTIONAL_THREAD_EVENT_FAILED")

    # audit
    try:
        audit(db, org_slug=org, user_id=None, action="admin_file_upload", request_id="admin", path="/api/admin/files/upload", status_code=200, latency_ms=0, meta={"file_id": f.id, "filename": f.filename, "is_institutional": True})
    except Exception:
        pass

    return {"file_id": f.id, "filename": f.filename, "status": "stored", "is_institutional": True, "extracted_chars": extracted_chars}
@app.get("/api/admin/costs/health")
def admin_costs_health(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    last = db.execute(select(CostEvent).where(CostEvent.org_slug == org).order_by(CostEvent.created_at.desc()).limit(1)).scalars().first()
    since = now_ts() - 86400
    cnt = db.execute(select(func.count()).select_from(CostEvent).where(CostEvent.org_slug == org, CostEvent.created_at >= since)).scalar()
    miss = db.execute(select(func.count()).select_from(CostEvent).where(CostEvent.org_slug == org, CostEvent.created_at >= since, CostEvent.usage_missing == True)).scalar()
    return {
        "ok": True,
        "org_slug": org,
        "count_24h": int(cnt or 0),
        "usage_missing_24h": int(miss or 0),
        "last_event_at": getattr(last, "created_at", None),
        "last_model": getattr(last, "model", None),
    }



@app.get("/api/admin/audit")
def admin_audit(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(AuditLog).where(AuditLog.org_slug == org).order_by(AuditLog.created_at.desc()).limit(200)).scalars().all()
    out = []
    for a in rows:
        try:
            meta = json.loads(a.meta) if a.meta else {}
        except Exception:
            meta = {}
        out.append(
            {
                "id": a.id,
                "org_slug": a.org_slug,
                "user_id": a.user_id,
                "action": a.action,
                "meta": meta,
                "request_id": a.request_id,
                "path": a.path,
                "status_code": a.status_code,
                "latency_ms": a.latency_ms,
                "created_at": a.created_at,
            }
        )
    return out
@app.get("/api/admin/audit/health")
def admin_audit_health(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    last = db.execute(select(AuditLog).where(AuditLog.org_slug == org).order_by(AuditLog.created_at.desc()).limit(1)).scalars().first()
    since = now_ts() - 86400
    cnt = db.execute(select(func.count()).select_from(AuditLog).where(AuditLog.org_slug == org, AuditLog.created_at >= since)).scalar()
    return {
        "ok": True,
        "org_slug": org,
        "count_24h": int(cnt or 0),
        "last_event_at": getattr(last, "created_at", None),
        "last_action": getattr(last, "action", None),
    }




class AgentIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: Optional[str] = Field(default=None, max_length=400)
    system_prompt: str = Field(default="", max_length=20000)
    model: Optional[str] = Field(default=None, max_length=80)
    embedding_model: Optional[str] = Field(default=None, max_length=80)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    rag_enabled: bool = True
    rag_top_k: int = Field(default=6, ge=1, le=20)
    is_default: bool = False
    # PATCH0100_14 (Pilar D)
    voice_id: Optional[str] = Field(default=None, max_length=40)  # alloy|echo|fable|onyx|nova|shimmer
    avatar_url: Optional[str] = Field(default=None, max_length=1000)

class AgentLinkIn(BaseModel):
    file_id: str
    enabled: bool = True

class AgentToAgentLinkIn(BaseModel):
    target_agent_ids: List[str] = Field(default_factory=list)
    mode: str = Field(default="consult")  # consult|delegate

class DelegateIn(BaseModel):
    source_agent_id: str = Field(min_length=1)
    target_agent_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1, max_length=8000)
    create_thread: bool = True
    thread_title: Optional[str] = None



@app.post("/api/agents/delegate")
def agent_delegate(inp: DelegateIn, x_org_slug: Optional[str] = Header(default=None), _admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    """Send a one-way instruction from source agent to target agent. Requires AgentLink(mode='delegate') enabled."""
    org = get_org(x_org_slug)

    source_agent_id = (inp.source_agent_id or "").strip()
    target_agent_id = (inp.target_agent_id or "").strip()
    if not source_agent_id or not target_agent_id:
        raise HTTPException(status_code=400, detail="source_agent_id and target_agent_id required")

    src = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == source_agent_id)).scalar_one_or_none()
    if not src:
        raise HTTPException(status_code=404, detail="Source agent not found")
    tgt = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == target_agent_id)).scalar_one_or_none()
    if not tgt:
        raise HTTPException(status_code=404, detail="Target agent not found")

    link = db.execute(
        select(AgentLink).where(
            AgentLink.org_slug == org,
            AgentLink.source_agent_id == source_agent_id,
            AgentLink.target_agent_id == target_agent_id,
            AgentLink.enabled == True,
            AgentLink.mode == "delegate",
        )
    ).scalar_one_or_none()
    if not link:
        raise HTTPException(status_code=403, detail="No delegate link from source to target")

    tid = None
    if inp.create_thread:
        title = (inp.thread_title or f"Instrução de {source_agent_id}").strip()[:200]
        t = Thread(id=new_id(), org_slug=org, title=title, created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id

    sys_msg = Message(id=new_id(), org_slug=org, thread_id=tid, role="system", content=f"[delegate] source_agent_id={source_agent_id}", created_at=now_ts())
    usr_msg = Message(id=new_id(), org_slug=org, thread_id=tid, role="user", content=inp.instruction, created_at=now_ts())
    db.add(sys_msg); db.add(usr_msg); db.commit()

    citations: List[Dict[str, Any]] = []
    if tgt and tgt.rag_enabled:
        agent_file_ids = get_agent_file_ids(db, org, [target_agent_id])
        citations = keyword_retrieve(db, org_slug=org, query=inp.instruction, top_k=int(tgt.rag_top_k or 6), file_ids=agent_file_ids)

    answer = _openai_answer(
        inp.instruction,
        citations,
        system_prompt=tgt.system_prompt if tgt else None,
        model_override=tgt.model if tgt else None,
        temperature=float(tgt.temperature) if (tgt and tgt.temperature is not None) else None,
    ) or "Recebido. Vou seguir as orientações."

    ass_msg = Message(id=new_id(), org_slug=org, thread_id=tid, role="assistant", content=answer, agent_id=tgt.id if tgt else None, agent_name=tgt.name if tgt else None, created_at=now_ts())
    db.add(ass_msg); db.commit()

    try:
        audit(db, org_slug=org, user_id=None, action="agent_delegate", request_id="delegate", path="/api/agents/delegate", status_code=200, latency_ms=0, meta={"source_agent_id": source_agent_id, "target_agent_id": target_agent_id})
    except Exception:
        pass

    return {"ok": True, "thread_id": tid, "answer": answer, "citations": citations}

@app.get("/api/agents")
def list_agents(x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_request_org(user, x_org_slug)
    ensure_core_agents(db, org)
    rows = db.execute(select(Agent).where(Agent.org_slug == org).order_by(Agent.updated_at.desc())).scalars().all()
    return [{"id": a.id, "name": a.name, "description": a.description, "rag_enabled": a.rag_enabled, "rag_top_k": a.rag_top_k, "model": a.model, "temperature": a.temperature, "is_default": a.is_default, "voice_id": getattr(a, 'voice_id', None), "avatar_url": getattr(a, 'avatar_url', None), "updated_at": a.updated_at} for a in rows]



@app.get("/api/admin/agents/{agent_id}/links")
def admin_get_agent_links(agent_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(
        select(AgentLink).where(
            AgentLink.org_slug == org,
            AgentLink.source_agent_id == agent_id,
            AgentLink.enabled == True,
        ).order_by(AgentLink.created_at.desc())
    ).scalars().all()
    return [{"id": r.id, "source_agent_id": r.source_agent_id, "target_agent_id": r.target_agent_id, "mode": r.mode, "enabled": r.enabled, "created_at": r.created_at} for r in rows]

@app.put("/api/admin/agents/{agent_id}/links")
def admin_put_agent_links(agent_id: str, inp: AgentToAgentLinkIn, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    # ensure agent exists
    src = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not src:
        raise HTTPException(status_code=404, detail="Agent not found")

    # disable existing links
    existing = db.execute(select(AgentLink).where(AgentLink.org_slug == org, AgentLink.source_agent_id == agent_id)).scalars().all()
    for e in existing:
        e.enabled = False
        db.add(e)

    # validate targets (same org)
    targets: List[str] = []
    if inp.target_agent_ids:
        targets = db.execute(select(Agent.id).where(Agent.org_slug == org, Agent.id.in_(inp.target_agent_ids))).scalars().all()

    mode = (inp.mode or "consult").strip() or "consult"
    count = 0
    for tid in targets:
        if tid == agent_id:
            continue
        db.add(AgentLink(id=new_id(), org_slug=org, source_agent_id=agent_id, target_agent_id=tid, mode=mode, enabled=True, created_at=now_ts()))
        count += 1

    db.commit()
    return {"ok": True, "count": count}

@app.get("/api/admin/agents")
def admin_agents(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    # Admin can list per-org (from header) or all if header omitted in single-tenant mode
    org = get_org(x_org_slug)
    rows = db.execute(select(Agent).where(Agent.org_slug == org).order_by(Agent.updated_at.desc()).limit(200)).scalars().all()
    return [{"id": a.id, "org_slug": a.org_slug, "name": a.name, "description": a.description, "system_prompt": a.system_prompt, "rag_enabled": a.rag_enabled, "rag_top_k": a.rag_top_k, "model": a.model, "embedding_model": a.embedding_model, "temperature": a.temperature, "is_default": a.is_default, "voice_id": getattr(a, 'voice_id', None), "avatar_url": getattr(a, 'avatar_url', None), "created_at": a.created_at, "updated_at": a.updated_at} for a in rows]

@app.post("/api/admin/agents")
def admin_create_agent(inp: AgentIn, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    ensure_core_agents(db, org)
    now = now_ts()
    # If setting as default, unset other defaults first
    if inp.is_default:
        db.execute(text("UPDATE agents SET is_default=0 WHERE org_slug=:org"), {"org": org})
    a = Agent(
        id=new_id(),
        org_slug=org,
        name=inp.name.strip(),
        description=inp.description,
        system_prompt=inp.system_prompt,
        model=inp.model,
        embedding_model=inp.embedding_model,
        temperature=str(inp.temperature) if inp.temperature is not None else None,
        rag_enabled=bool(inp.rag_enabled),
        rag_top_k=inp.rag_top_k,
        is_default=bool(inp.is_default),
        voice_id=inp.voice_id or "nova",
        avatar_url=inp.avatar_url,
        created_at=now,
        updated_at=now,
    )
    db.add(a)
    db.commit()
    return {"id": a.id}

@app.put("/api/admin/agents/{agent_id}")
def admin_update_agent(agent_id: str, inp: AgentIn, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    a = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not a:
        raise HTTPException(status_code=404, detail="Agent not found")
    # If setting as default, unset other defaults first
    if inp.is_default and not a.is_default:
        db.execute(text("UPDATE agents SET is_default=0 WHERE org_slug=:org"), {"org": org})
    a.name = inp.name.strip()
    a.description = inp.description
    a.system_prompt = inp.system_prompt
    a.model = inp.model
    a.embedding_model = inp.embedding_model
    a.temperature = str(inp.temperature) if inp.temperature is not None else None
    a.rag_enabled = bool(inp.rag_enabled)
    a.rag_top_k = inp.rag_top_k
    a.is_default = bool(inp.is_default)
    a.voice_id = inp.voice_id or getattr(a, 'voice_id', None) or "nova"
    a.avatar_url = inp.avatar_url if inp.avatar_url is not None else getattr(a, 'avatar_url', None)
    a.updated_at = now_ts()
    db.add(a)
    db.commit()
    return {"ok": True}

@app.delete("/api/admin/agents/{agent_id}")
def admin_delete_agent(agent_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    a = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not a:
        raise HTTPException(status_code=404, detail="Agent not found")
    db.execute(text("DELETE FROM agent_knowledge WHERE org_slug=:org AND agent_id=:aid"), {"org": org, "aid": agent_id})
    db.delete(a)
    db.commit()
    return {"ok": True}

@app.get("/api/admin/agents/{agent_id}/knowledge")
def admin_agent_knowledge(agent_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug == org, AgentKnowledge.agent_id == agent_id).order_by(AgentKnowledge.created_at.desc())).scalars().all()
    return [{"id": r.id, "file_id": r.file_id, "enabled": r.enabled, "created_at": r.created_at} for r in rows]

@app.post("/api/admin/agents/{agent_id}/knowledge")
def admin_add_agent_knowledge(agent_id: str, inp: AgentLinkIn, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    # ensure agent exists
    a = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not a:
        raise HTTPException(status_code=404, detail="Agent not found")
    # upsert
    existing = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug == org, AgentKnowledge.agent_id == agent_id, AgentKnowledge.file_id == inp.file_id)).scalar_one_or_none()
    if existing:
        existing.enabled = bool(inp.enabled)
        db.add(existing)
        db.commit()
        return {"id": existing.id}
    r = AgentKnowledge(id=new_id(), org_slug=org, agent_id=agent_id, file_id=inp.file_id, enabled=bool(inp.enabled), created_at=now_ts())
    db.add(r)
    db.commit()
    return {"id": r.id}

@app.delete("/api/admin/agents/{agent_id}/knowledge/{link_id}")
def admin_remove_agent_knowledge(agent_id: str, link_id: str, _admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    r = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug == org, AgentKnowledge.agent_id == agent_id, AgentKnowledge.id == link_id)).scalar_one_or_none()
    if not r:
        raise HTTPException(status_code=404, detail="Link not found")
    db.delete(r)
    db.commit()
    return {"ok": True}
@app.get("/api/admin/pending_users")
def admin_pending_users(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(User).where(User.org_slug == org, User.approved_at == None).order_by(User.created_at.desc()).limit(500)).scalars().all()
    return [{"id": u.id, "org_slug": u.org_slug, "name": u.name, "email": u.email, "role": u.role, "created_at": u.created_at} for u in rows]


@app.get("/api/admin/approvals/meta")
def admin_approvals_meta(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None)):
    org = get_org(x_org_slug)
    return {"ok": True, "org_slug": org}

@app.get("/api/admin/approvals")
def admin_approvals(_admin=Depends(require_admin_access), x_org_slug: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    # Backwards-compatible alias
    return admin_pending_users(_admin=_admin, x_org_slug=x_org_slug, db=db)


# ================================
# PATCH0100_13 — Text-to-Speech (TTS) Endpoint
# ================================

class TTSIn(BaseModel):
    text: str = Field(min_length=1, max_length=4096)
    voice: Optional[str] = "nova"  # alloy, echo, fable, onyx, nova, shimmer
    speed: float = 1.0
    agent_id: Optional[str] = None  # resolve voice from agent config
    message_id: Optional[str] = None  # STAB: resolve agent (and voice) from persisted message


@app.post("/api/chat/stream")
def chat_stream(
    inp: ChatIn,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """SSE streaming endpoint (POST) used by realtime UI."""
    # STAB: resolve_org — tenant do JWT
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")

    tid = inp.thread_id
    if not tid:
        t = Thread(id=new_id(), org_slug=org, title="Nova conversa", created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id
        _ensure_thread_owner(db, org, tid, uid)
    else:
        if user.get("role") != "admin":
            _require_thread_member(db, org, tid, uid)

    m_user = Message(
        id=new_id(),
        org_slug=org,
        thread_id=tid,
        user_id=user.get("sub"),
        user_name=user.get("name"),
        role="user",
        content=inp.message,
        created_at=now_ts(),
    )
    db.add(m_user)
    db.commit()

    # Determine agents (core team for @Team)
    mention_tokens = []
    try:
        mention_tokens = re.findall(r"@([A-Za-z0-9_\-]{2,64})", inp.message or "")
        seen=set()
        mention_tokens=[m for m in mention_tokens if not (m.lower() in seen or seen.add(m.lower()))]
    except Exception:
        mention_tokens=[]
    has_team = any(m.strip().lower() in ("time","team") for m in (mention_tokens or []))

    all_agents = db.execute(select(Agent).where(Agent.org_slug == org)).scalars().all()
    alias_to_agent: Dict[str, Any] = {}
    for a in all_agents:
        if not a or not a.name:
            continue
        full = a.name.strip().lower()
        alias_to_agent[full] = a
        first = full.split()[0] if full.split() else full
        if first:
            alias_to_agent.setdefault(first, a)

    # F-02 FIX: usar _select_target_agents (paridade com /api/chat — 9 agentes em @Team)
    # Antes: hardcoded apenas ["orkio (ceo)", "chris (vp/cfo)", "orion (cto)"]
    target_agents = _select_target_agents(db, org, inp, alias_to_agent, mention_tokens, has_team)

    prev = db.execute(
        select(Message)
        .where(Message.org_slug==org, Message.thread_id==tid, Message.id!=m_user.id)
        .order_by(Message.created_at.asc())
    ).scalars().all()
    prev=prev[-24:]

    def sse_event(event: str, payload: Dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    # V2V-PATCH: trace_id propagado pelo frontend via X-Trace-Id (injetado em ChatIn)
    trace_id = getattr(inp, "trace_id", None) or new_id()

    def gen():
        # V2V-PATCH: todo o gen() envolto em try/except — garante done mesmo em exceção
        try:
            yield sse_event("status", {"thread_id": tid, "status": "Gerando resposta...", "trace_id": trace_id})
            for agent in target_agents:
                yield sse_event("status", {
                    "thread_id": tid, "agent": agent.name,
                    "status": f"Aguardando {agent.name}...", "trace_id": trace_id,
                })
                history: List[Dict[str, str]] = []
                for pm in prev:
                    role = "assistant" if pm.role == "assistant" else ("system" if pm.role == "system" else "user")
                    if has_team and role == "assistant" and pm.agent_id != agent.id:
                        continue
                    history.append({"role": role, "content": pm.content or ""})

                user_msg = _build_agent_prompt(agent, inp.message, has_team, mention_tokens)

                try:
                    agent_file_ids = get_agent_file_ids(db, org, [agent.id] + get_linked_agent_ids(db, org, agent.id))
                    effective_top_k = (agent.rag_top_k if agent and agent.rag_enabled else inp.top_k)
                    citations = keyword_retrieve(db, org_slug=org, query=inp.message, top_k=effective_top_k, file_ids=agent_file_ids) if (not agent) or agent.rag_enabled else []
                    temperature = float(agent.temperature) if agent and agent.temperature else None

                    ans_obj = _openai_answer(
                        user_msg, citations, history=history,
                        system_prompt=(agent.system_prompt if agent else None),
                        model_override=(agent.model if agent else None),
                        temperature=temperature,
                    )
                    answer = ((ans_obj.get("text") if ans_obj else "") or "").strip()

                    if not answer:
                        # LLM retornou vazio — fallback seguro
                        answer = "Não consegui gerar uma resposta no momento. Tente novamente."
                        logger.warning(
                            "v2v_chat_fail trace_id=%s org=%s agent=%s reason=empty_answer",
                            trace_id, org, agent.name,
                        )
                    else:
                        logger.info(
                            "v2v_chat_ok trace_id=%s org=%s thread=%s agent=%s chars=%d",
                            trace_id, org, tid, agent.name, len(answer),
                        )

                    m_ass = Message(
                        id=new_id(), org_slug=org, thread_id=tid,
                        role="assistant", content=answer,
                        created_at=now_ts(), agent_id=agent.id, agent_name=agent.name,
                    )
                    db.add(m_ass)
                    db.commit()

                    _track_cost(db, org, uid, tid, m_ass.id, agent, None, user_msg, answer, streaming=True, estimated=True)

                    chunk_size = 140
                    for i in range(0, len(answer), chunk_size):
                        yield sse_event("chunk", {
                            "thread_id": tid, "agent": agent.name,
                            "delta": answer[i:i + chunk_size],
                            "message_id": m_ass.id, "trace_id": trace_id,
                        })
                    yield sse_event("done", {
                        "thread_id": tid, "agent": agent.name,
                        "message_id": m_ass.id, "trace_id": trace_id,
                    })

                except Exception as agent_err:
                    # V2V-PATCH: erro por agente — emite error para este agente, continua os demais
                    err_msg = str(agent_err)
                    logger.exception(
                        "v2v_chat_fail trace_id=%s org=%s agent=%s error=%s",
                        trace_id, org, agent.name, err_msg,
                    )
                    yield sse_event("error", {
                        "thread_id": tid, "agent": agent.name,
                        "error": f"Erro ao processar {agent.name}: {err_msg}",
                        "trace_id": trace_id,
                    })
                    # ainda emite done por agente para o frontend poder sequenciar TTS
                    yield sse_event("done", {"thread_id": tid, "agent": agent.name, "trace_id": trace_id})

            # V2V-PATCH: done global — SEMPRE emitido, mesmo após erros parciais
            yield sse_event("done", {"thread_id": tid, "done": True, "trace_id": trace_id})

        except Exception as fatal_err:
            # V2V-PATCH: erro fatal (DB, auth, etc.) — emite error + done para não travar o frontend
            logger.exception(
                "v2v_stream_fatal trace_id=%s org=%s thread=%s error=%s",
                trace_id, org, tid, str(fatal_err),
            )
            try:
                yield sse_event("error", {
                    "thread_id": tid,
                    "error": f"Erro interno no servidor. Tente novamente.",
                    "trace_id": trace_id,
                })
                yield sse_event("done", {"thread_id": tid, "done": True, "trace_id": trace_id})
            except Exception:
                pass  # conexão já fechada

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"X-Trace-Id": trace_id})

@app.post("/api/tts")
async def tts_endpoint(
    inp: TTSIn,
    x_org_slug: Optional[str] = Header(default=None),
    x_trace_id: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """V2V-PATCH: Generate speech audio from text (OpenAI TTS).
    Returns audio/mpeg. Resolves voice: message_id → agent_id → inp.voice → nova.
    Emits structured logs: v2v_tts_ok / v2v_tts_fail."""
    trace_id = x_trace_id or new_id()
    if OpenAI is None:
        raise HTTPException(status_code=503, detail="OpenAI SDK not available")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    # Resolve voice: message_id → agent_id → inp.voice → nova
    voice = inp.voice or "nova"
    org = get_request_org(user, x_org_slug)
    _VALID_VOICES = ("alloy","ash","ballad","coral","echo","fable","onyx","nova","sage","shimmer","verse","marin","cedar")
    resolved_via = "default"
    try:
        if inp.message_id:
            msg = db.execute(select(Message).where(
                Message.org_slug == org, Message.id == inp.message_id
            )).scalar_one_or_none()
            if msg and msg.agent_id:
                agent = db.execute(select(Agent).where(
                    Agent.org_slug == org, Agent.id == msg.agent_id
                )).scalar_one_or_none()
                if agent and getattr(agent, "voice_id", None):
                    voice = agent.voice_id
                    resolved_via = f"message_id→agent:{agent.name}"
        elif inp.agent_id:
            agent = db.execute(select(Agent).where(
                Agent.org_slug == org, Agent.id == inp.agent_id
            )).scalar_one_or_none()
            if agent and getattr(agent, "voice_id", None):
                voice = agent.voice_id
                resolved_via = f"agent_id:{agent.name}"
        elif inp.voice and inp.voice in _VALID_VOICES:
            resolved_via = "inp.voice"
    except Exception:
        logger.exception("TTS_VOICE_RESOLVE_FAILED trace_id=%s", trace_id)

    voice = voice if voice in _VALID_VOICES else "nova"
    speed = max(0.25, min(4.0, inp.speed))

    logger.info(
        "v2v_play_start trace_id=%s org=%s voice=%s resolved_via=%s chars=%d",
        trace_id, org, voice, resolved_via, len(inp.text),
    )

    try:
        client = OpenAI(api_key=api_key)
        response = client.audio.speech.create(
            model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts",
            voice=voice,
            input=inp.text[:4096],
            speed=speed,
            response_format="mp3",
        )
        from fastapi.responses import StreamingResponse
        import io
        audio_bytes = _read_audio_bytes(response)
        logger.info(
            "v2v_tts_ok trace_id=%s org=%s voice=%s bytes=%d",
            trace_id, org, voice, len(audio_bytes),
        )
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "inline; filename=tts.mp3",
                "Cache-Control": "no-cache",
                "X-Trace-Id": trace_id,
                "X-V2V-Voice": voice,
                "X-V2V-Resolved-Via": resolved_via,
            },
        )
    except Exception as e:
        logger.exception("v2v_tts_fail trace_id=%s error=%s", trace_id, str(e))
        raise HTTPException(status_code=502, detail=f"TTS generation failed: {str(e)} (check OPENAI_TTS_MODEL/voice/key)")


# Public TTS for landing page (rate-limited by text length)
@app.post("/api/public/tts")
async def public_tts_endpoint(inp: TTSIn, request: Request):
    """Public TTS endpoint (no auth) — limited to 500 chars for landing/demo."""
    if len(inp.text) > 500:
        raise HTTPException(status_code=400, detail="Public TTS limited to 500 characters")
    # Rate limit: máximo PUBLIC_TTS_MAX_PER_MINUTE chamadas/IP/minuto
    _ip = request.client.host if request.client else "unknown"
    _now = time.time()
    with _public_tts_lock:
        calls = _public_tts_calls.get(_ip, [])
        calls = [t for t in calls if _now - t < 60]
        if len(calls) >= _PUBLIC_TTS_MAX_PER_MINUTE:
            # Atualizar mesmo no 429 para não vazar entry vazia
            _public_tts_calls[_ip] = calls
            raise HTTPException(status_code=429, detail="Too many TTS requests. Try again in a minute.")
        calls.append(_now)
        _public_tts_calls[_ip] = calls
        # F-08 FIX: eviction periódica — remover IPs com janela expirada para evitar memory leak
        # Executa 1/50 das chamadas (heurística barata, sem overhead de timer separado)
        if len(_public_tts_calls) > 200:
            _stale = [ip for ip, ts_list in _public_tts_calls.items()
                      if not ts_list or (_now - max(ts_list)) > 120]
            for ip in _stale:
                del _public_tts_calls[ip]
    if OpenAI is None:
        raise HTTPException(status_code=503, detail="OpenAI SDK not available")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    voice = inp.voice if inp.voice in ("alloy", "echo", "fable", "onyx", "nova", "shimmer") else "nova"
    try:
        client = OpenAI(api_key=api_key)
        response = client.audio.speech.create(
            model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts",
            voice=voice,
            input=inp.text[:500],
            speed=max(0.25, min(4.0, inp.speed)),
            response_format="mp3",
        )
        from fastapi.responses import StreamingResponse
        import io
        return StreamingResponse(
            io.BytesIO(response.content),
            media_type="audio/mpeg",
            headers={"Content-Disposition": "inline; filename=tts.mp3", "Cache-Control": "no-cache"},
        )
    except Exception as e:
        logger.exception("PUBLIC_TTS_FAILED")
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")


# Speech-to-Text (STT) endpoint using Whisper
@app.post("/api/stt")
async def stt_endpoint(
    file: UploadFile = UpFile(...),
    x_org_slug: Optional[str] = Header(default=None),
    x_trace_id: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """V2V-PATCH: Transcribe audio to text (Whisper).
    Accepts audio/webm, mp3, wav, ogg, m4a. Returns {text, language, trace_id}.
    Emits structured logs: v2v_record_received, v2v_stt_ok / v2v_stt_fail."""
    trace_id = x_trace_id or new_id()
    org = _resolve_org(user, x_org_slug)

    allowed_types = {"audio/webm", "audio/mpeg", "audio/mp3", "audio/wav",
                     "audio/ogg", "audio/m4a", "audio/mp4", "video/webm"}
    ct = (file.content_type or "").lower()
    fname = (file.filename or "audio.webm").lower()

    logger.info(
        "v2v_record_received trace_id=%s org=%s content_type=%s filename=%s",
        trace_id, org, ct, fname,
    )

    if OpenAI is None:
        logger.warning("v2v_stt_fail trace_id=%s reason=sdk_unavailable", trace_id)
        raise HTTPException(status_code=503, detail="OpenAI SDK not available")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("v2v_stt_fail trace_id=%s reason=no_api_key", trace_id)
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    if ct not in allowed_types and not any(fname.endswith(ext) for ext in [".webm", ".mp3", ".wav", ".ogg", ".m4a", ".mp4"]):
        logger.warning("v2v_stt_fail trace_id=%s reason=bad_format ct=%s", trace_id, ct)
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {ct}. Use webm, mp3, wav, ogg or m4a.")

    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        logger.warning("v2v_stt_fail trace_id=%s reason=file_too_large bytes=%d", trace_id, len(content))
        raise HTTPException(status_code=400, detail="Audio file too large (max 25MB)")

    if len(content) < 100:
        logger.warning("v2v_stt_fail trace_id=%s reason=file_too_small bytes=%d", trace_id, len(content))
        raise HTTPException(status_code=400, detail="Audio file too small — recording may have failed.")

    try:
        import tempfile
        suffix = "." + (fname.rsplit(".", 1)[-1] if "." in fname else "webm")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            client = OpenAI(api_key=api_key)
            with open(tmp_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model=os.getenv("OPENAI_STT_MODEL","gpt-4o-mini-transcribe").strip() or "whisper-1",
                    file=audio_file,
                    language="pt",
                )
            text = (transcript.text or "").strip()
            logger.info(
                "v2v_stt_ok trace_id=%s org=%s chars=%d preview=%r",
                trace_id, org, len(text), text[:60],
            )
            return {"text": text, "language": "pt", "trace_id": trace_id}
        finally:
            try:
                import os as _os
                _os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        logger.exception("v2v_stt_fail trace_id=%s error=%s", trace_id, str(e))
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


# ==========================
# Realtime/WebRTC (V2V) support
# ==========================
class RealtimeClientSecretReq(BaseModel):
    # Request an ephemeral client secret for the OpenAI Realtime API (WebRTC).
    agent_id: Optional[str] = None
    voice: str = Field(default="cedar", description="Realtime voice id (e.g. nova, alloy, echo).")
    model: str = Field(default="gpt-realtime-mini", description="Realtime model name.")
    ttl_seconds: int = Field(default=600, ge=10, le=7200, description="Client secret TTL in seconds.")


class RealtimeStartReq(BaseModel):
    agent_id: Optional[str] = None
    thread_id: Optional[str] = None
    voice: str = Field(default="cedar")
    model: str = Field(default="gpt-realtime-mini")
    ttl_seconds: int = Field(default=600, ge=10, le=7200)

class RealtimeEventIn(BaseModel):
    session_id: str
    event_type: str
    role: str = Field(description="user|assistant|system")
    content: Optional[str] = None
    created_at: Optional[int] = None  # epoch ms; server will default to now
    is_final: Optional[bool] = None
    meta: Optional[Dict[str, Any]] = None

class RealtimeEndReq(BaseModel):
    session_id: str
    ended_at: Optional[int] = None  # epoch ms
    meta: Optional[Dict[str, Any]] = None



# =========================
# Realtime Voice Normalization
# =========================
# The OpenAI Realtime API supports a restricted set of voice ids.
# We normalize any legacy/invalid voice ids to a safe default ("cedar"),
# and map older Orkio voice ids (e.g. "nova") into supported ones.

REALTIME_VOICE_SUPPORTED = {
    "alloy", "ash", "ballad", "coral",
    "echo", "sage", "shimmer", "verse",
    "marin", "cedar",
}

REALTIME_VOICE_ALIASES = {
    # legacy -> supported
    "nova": "cedar",
    "onyx": "echo",
    "fable": "sage",
    "shimmer": "shimmer",
    "echo": "echo",
    "alloy": "alloy",
}

def normalize_realtime_voice(voice: str | None, default: str = "cedar") -> str:
    if not voice:
        return default
    v = str(voice).strip().lower()
    if v in REALTIME_VOICE_SUPPORTED:
        return v
    if v in REALTIME_VOICE_ALIASES:
        return REALTIME_VOICE_ALIASES[v]
    return default

@app.post("/api/realtime/client_secret")
async def realtime_client_secret(
    body: RealtimeClientSecretReq,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Mint a short-lived Realtime client secret for browser WebRTC connections.
    if OpenAI is None:
        raise HTTPException(status_code=503, detail="OpenAI SDK not available")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    org = _resolve_org(user, x_org_slug)

    # Optional: inject agent instructions as session prompt (keeps behavior aligned with Orkio agents)
    instructions = None
    agent_voice = None
    if body.agent_id is not None:
        agent = db.execute(select(Agent).where(Agent.id == body.agent_id, Agent.org_slug == org)).scalar_one_or_none()
        if agent:
            instructions = (agent.system_prompt or "").strip()[:8000] or None
            agent_voice = ((getattr(agent, "voice_id", None) or "") or "").strip() or None

    # Choose voice: explicit > agent default > fallback
    voice_raw = body.voice or agent_voice or os.getenv("OPENAI_REALTIME_VOICE_DEFAULT", "cedar")

    # Normalize to supported voices to avoid Realtime mint failures
    voice = normalize_realtime_voice(voice_raw, default=os.getenv("OPENAI_REALTIME_VOICE_DEFAULT", "cedar"))
    session_cfg: Dict[str, Any] = {
        "type": "realtime",
        "model": body.model,
        "audio": {
            "output": {"voice": voice},
            # Let the server detect turns for lowest-latency voice UX
            "input": {
                "turn_detection": {"type": "server_vad", "create_response": False},
                # Optional transcription for UI captions / logs
                "transcription": {"model": os.getenv("OPENAI_REALTIME_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")},
            },
        },
    }
    if instructions:
        session_cfg["instructions"] = instructions

    payload = {
        "expires_after": {"anchor": "created_at", "seconds": body.ttl_seconds},
        "session": session_cfg,
    }

    # Prefer SDK (if present), fallback to direct REST call.
    try:
        client = OpenAI(api_key=api_key)
        secret_obj = client.realtime.client_secrets.create(**payload)  # type: ignore[attr-defined]
        value = getattr(secret_obj, "value", None) or (secret_obj.get("value") if isinstance(secret_obj, dict) else None)
        session = getattr(secret_obj, "session", None) or (secret_obj.get("session") if isinstance(secret_obj, dict) else None)
        if not value:
            raise RuntimeError("Realtime client secret missing in SDK response")
        return {"value": value, "session": session}
    except Exception as sdk_err:
        try:
            import urllib.request, json as _json

            req = urllib.request.Request(
                "https://api.openai.com/v1/realtime/client_secrets",
                data=_json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            if not data.get("value"):
                raise RuntimeError("Realtime client secret missing in REST response")
            return {"value": data["value"], "session": data.get("session"), "sdk_fallback": True}
        except Exception as rest_err:
            logger.exception("realtime_client_secret_failed org=%s sdk_err=%s rest_err=%s", org, sdk_err, rest_err)
            raise HTTPException(status_code=502, detail="Failed to mint Realtime client secret")


@app.post("/api/realtime/start")
async def realtime_start(
    body: RealtimeStartReq,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Start a Realtime/WebRTC session bound to an Orkio agent and thread, returning:
    - session_id (for audit / event logging)
    - thread_id (created if missing)
    - client_secret value for browser WebRTC connection
    This ensures the realtime voice is never a generic assistant.
    """
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")
    uname = user.get("name")

    # Resolve thread
    tid = body.thread_id
    if not tid:
        t = Thread(id=new_id(), org_slug=org, title="Realtime", created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id
        _ensure_thread_owner(db, org, tid, uid)
    else:
        if user.get("role") != "admin":
            _require_thread_member(db, org, tid, uid)

    agent_id = body.agent_id
    agent_name = None
    instructions = None
    agent_voice = None
    if agent_id is not None:
        agent = db.execute(select(Agent).where(Agent.id == agent_id, Agent.org_slug == org)).scalar_one_or_none()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found for this tenant")
        agent_name = agent.name
        instructions = (agent.system_prompt or "").strip()[:8000] or None
        agent_voice = ((getattr(agent, "voice_id", None) or "") or "").strip() or None

    voice = body.voice or agent_voice or os.getenv("OPENAI_TTS_VOICE_DEFAULT", "nova")

    # Create session record
    sid = str(uuid.uuid4())
    rs = RealtimeSession(
        id=sid,
        org_slug=org,
        thread_id=tid,
        agent_id=str(agent_id) if agent_id is not None else None,
        agent_name=agent_name,
        user_id=uid,
        user_name=uname,
        model=body.model,
        voice=voice,
        started_at=now_ts(),
        meta=json.dumps({"ttl_seconds": body.ttl_seconds}),
    )
    db.add(rs)
    db.commit()

    # Mint client secret using the same logic as /client_secret, but ensure instructions are injected.
    r = await realtime_client_secret(
        RealtimeClientSecretReq(agent_id=agent_id, voice=voice, model=body.model, ttl_seconds=body.ttl_seconds),
        x_org_slug=x_org_slug,
        user=user,
        db=db,
    )

    # Audit
    _audit(db, org, uid, action="realtime.session.start", meta={"session_id": sid, "thread_id": tid, "agent_id": agent_id, "model": body.model, "voice": voice})

    return {"ok": True, "session_id": sid, "thread_id": tid, "agent": {"id": agent_id, "name": agent_name}, "client_secret": r.get("value"), "realtime_session": r.get("session")}


@app.post("/api/realtime/event")
def realtime_event(
    body: RealtimeEventIn,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Persist realtime transcript/response events for auditability.
    Frontend should POST here for:
      - transcript deltas/finals (role=user)
      - response deltas/finals (role=assistant)
    If is_final=True, we also persist a Message into the thread timeline.
    """
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")

    rs = db.execute(select(RealtimeSession).where(RealtimeSession.id == body.session_id, RealtimeSession.org_slug == org)).scalar_one_or_none()
    if not rs:
        raise HTTPException(status_code=404, detail="Realtime session not found")

    # Membership check (admin bypass)
    if user.get("role") != "admin":
        _require_thread_member(db, org, rs.thread_id, uid)

    ts = int(body.created_at or now_ts())
    agent_id = rs.agent_id if body.role != "user" else None
    agent_name = rs.agent_name if body.role != "user" else None

    ev = RealtimeEvent(
        id=new_id(),
        org_slug=org,
        session_id=rs.id,
        thread_id=rs.thread_id,
        role=body.role,
        agent_id=agent_id,
        agent_name=agent_name,
        event_type=body.event_type,
        content=(body.content or ""),
        created_at=ts,
        meta=json.dumps(body.meta or {}),
    )
    db.add(ev)

    # Also write to thread messages on final events
    if body.is_final and body.content:
        if body.role == "user":
            m = Message(
                id=new_id(),
                org_slug=org,
                thread_id=rs.thread_id,
                user_id=rs.user_id,
                user_name=rs.user_name,
                role="user",
                content=body.content,
                created_at=ts,
            )
        else:
            m = Message(
                id=new_id(),
                org_slug=org,
                thread_id=rs.thread_id,
                user_id=None,
                user_name=None,
                role="assistant",
                content=body.content,
                agent_id=agent_id,
                agent_name=agent_name,
                created_at=ts,
            )
        db.add(m)

    _audit(db, org, uid, action="realtime.event", meta={"session_id": rs.id, "thread_id": rs.thread_id, "event_type": body.event_type, "role": body.role, "is_final": bool(body.is_final)})

    db.commit()
    return {"ok": True}



class RealtimeEventsBatchReq(BaseModel):
    session_id: str
    events: List[RealtimeEventIn]


@app.post("/api/realtime/events:batch")
def realtime_events_batch(
    body: RealtimeEventsBatchReq,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Persist a batch of realtime events for auditability.
    This is the preferred path for WebRTC clients to avoid per-event HTTP overhead.
    For each event with is_final=True, we also persist a Message into the thread timeline.
    """
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")

    rs = db.execute(select(RealtimeSession).where(RealtimeSession.id == body.session_id, RealtimeSession.org_slug == org)).scalar_one_or_none()
    if not rs:
        raise HTTPException(status_code=404, detail="Realtime session not found")

    if user.get("role") != "admin":
        _require_thread_member(db, org, rs.thread_id, uid)

    now = int(now_ts())
    ev_rows: List[RealtimeEvent] = []
    msg_rows: List[Message] = []

    for item in body.events:
        ts = int(item.created_at or now)
        agent_id = rs.agent_id if item.role != "user" else None
        agent_name = rs.agent_name if item.role != "user" else None

        ev_rows.append(
            RealtimeEvent(
                id=new_id(),
                org_slug=org,
                session_id=rs.id,
                thread_id=rs.thread_id,
                role=item.role,
                agent_id=agent_id,
                agent_name=agent_name,
                event_type=item.event_type,
                content=item.content,
                created_at=ts,
                meta=json.dumps(item.meta or {}, ensure_ascii=False) if item.meta is not None else None,
            )
        )

        if item.is_final and (item.content or "").strip():
            role = "user" if item.role == "user" else "assistant"
            msg_rows.append(
                Message(
                    id=new_id(),
                    org_slug=org,
                    thread_id=rs.thread_id,
                    user_id=rs.user_id if role == "user" else None,
                    user_name=rs.user_name if role == "user" else None,
                    role=role,
                    content=item.content,
                    agent_id=rs.agent_id if role != "user" else None,
                    agent_name=rs.agent_name if role != "user" else None,
                    created_at=ts,
                )
            )

    if ev_rows:
        db.add_all(ev_rows)
    if msg_rows:
        db.add_all(msg_rows)

    db.commit()
    return {"inserted_events": len(ev_rows), "inserted_messages": len(msg_rows)}


@app.post("/api/realtime/end")
def realtime_end(
    body: RealtimeEndReq,
    x_org_slug: Optional[str] = Header(default=None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    org = _resolve_org(user, x_org_slug)
    uid = user.get("sub")

    rs = db.execute(select(RealtimeSession).where(RealtimeSession.id == body.session_id, RealtimeSession.org_slug == org)).scalar_one_or_none()
    if not rs:
        raise HTTPException(status_code=404, detail="Realtime session not found")

    if user.get("role") != "admin":
        _require_thread_member(db, org, rs.thread_id, uid)

    rs.ended_at = int(body.ended_at or now_ts())
    # merge meta
    try:
        cur = json.loads(rs.meta) if rs.meta else {}
    except Exception:
        cur = {}
    if body.meta:
        cur.update(body.meta)
    rs.meta = json.dumps(cur)

    _audit(db, org, uid, action="realtime.session.end", meta={"session_id": rs.id, "thread_id": rs.thread_id})

    db.commit()
    return {"ok": True}

