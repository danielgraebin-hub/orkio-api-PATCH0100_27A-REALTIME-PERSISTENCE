from __future__ import annotations
from sqlalchemy import Column, String, Text, BigInteger, Integer, LargeBinary, Boolean, Numeric, UniqueConstraint, CheckConstraint, Index
from .db import Base

class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    email = Column(String, index=True, nullable=False)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False, default="user")  # user|admin
    salt = Column(String, nullable=False)
    pw_hash = Column(String, nullable=False)
    created_at = Column(BigInteger, nullable=False)
    approved_at = Column(BigInteger, nullable=True)

class Thread(Base):
    __tablename__ = "threads"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    title = Column(String, nullable=False)
    created_at = Column(BigInteger, nullable=False)

class Message(Base):
    __tablename__ = "messages"
    # F-09 FIX: índice composto (org_slug, thread_id) — consulta list_messages é O(log N) em vez de full-scan
    __table_args__ = (
        Index("ix_messages_org_thread", "org_slug", "thread_id"),
    )
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    thread_id = Column(String, index=True, nullable=False)
    user_id = Column(String, nullable=True)
    user_name = Column(String, nullable=True)
    role = Column(String, nullable=False)  # user|assistant|system
    content = Column(Text, nullable=False)
    agent_id = Column(String, nullable=True)
    agent_name = Column(String, nullable=True)
    created_at = Column(BigInteger, nullable=False)

class File(Base):
    __tablename__ = "files"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    thread_id = Column(String, index=True, nullable=True)
    uploader_id = Column(String, nullable=True)
    uploader_name = Column(String, nullable=True)
    uploader_email = Column(String, nullable=True)
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=True)
    origin = Column(String, nullable=False, default='unknown')  # chat|agent|institutional
    scope_thread_id = Column(String, nullable=True)
    scope_agent_id = Column(String, nullable=True)
    mime_type = Column(String, nullable=True)
    size_bytes = Column(Integer, nullable=False, default=0)
    content = Column(LargeBinary, nullable=True)
    extraction_failed = Column(Boolean, nullable=False, default=False)
    is_institutional = Column(Boolean, nullable=False, default=False)
    created_at = Column(BigInteger, nullable=False)

class FileText(Base):
    __tablename__ = "file_texts"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    file_id = Column(String, index=True, nullable=False)
    text = Column(Text, nullable=False)
    extracted_chars = Column(Integer, nullable=False, default=0)
    created_at = Column(BigInteger, nullable=False)

class FileChunk(Base):
    __tablename__ = "file_chunks"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    file_id = Column(String, index=True, nullable=False)
    idx = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    agent_id = Column(String, nullable=True)
    agent_name = Column(String, nullable=True)
    created_at = Column(BigInteger, nullable=False)

class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    user_id = Column(String, nullable=True)
    action = Column(String, nullable=False)
    meta = Column(Text, nullable=True)
    request_id = Column(String, nullable=True)
    path = Column(String, nullable=True)
    status_code = Column(Integer, nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(BigInteger, nullable=False)


class Agent(Base):
    __tablename__ = "agents"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    system_prompt = Column(Text, nullable=False, default="")
    model = Column(String, nullable=True)
    embedding_model = Column(String, nullable=True)
    temperature = Column(String, nullable=True)
    rag_enabled = Column(Boolean, nullable=False, default=True)
    rag_top_k = Column(Integer, nullable=False, default=6)
    is_default = Column(Boolean, nullable=False, default=False)
    # PATCH0100_14 (Pilar D): Voice personality + avatar
    voice_id = Column(String, nullable=True, default="nova")  # alloy|echo|fable|onyx|nova|shimmer
    avatar_url = Column(String, nullable=True)  # URL to agent avatar image
    created_at = Column(BigInteger, nullable=False)
    updated_at = Column(BigInteger, nullable=False)

class AgentKnowledge(Base):
    __tablename__ = "agent_knowledge"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    agent_id = Column(String, index=True, nullable=False)
    file_id = Column(String, index=True, nullable=False)
    enabled = Column(Boolean, nullable=False, default=True)
    created_at = Column(BigInteger, nullable=False)


class AgentLink(Base):
    __tablename__ = "agent_links"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    source_agent_id = Column(String, index=True, nullable=False)
    target_agent_id = Column(String, index=True, nullable=False)
    mode = Column(String, nullable=False, default="consult")
    enabled = Column(Boolean, nullable=False, default=True)
    created_at = Column(BigInteger, nullable=False)


class CostEvent(Base):
    __tablename__ = "cost_events"
    # F-09 FIX: índice composto (org_slug, created_at) — admin_costs usa ORDER BY created_at DESC com filtro por org
    __table_args__ = (
        Index("ix_cost_events_org_created", "org_slug", "created_at"),
    )
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    user_id = Column(String, nullable=True)
    thread_id = Column(String, index=True, nullable=True)
    message_id = Column(String, index=True, nullable=True)
    agent_id = Column(String, index=True, nullable=True)
    provider = Column(String, nullable=True)
    model = Column(String, nullable=True, index=True)
    prompt_tokens = Column(Integer, nullable=False, default=0)
    completion_tokens = Column(Integer, nullable=False, default=0)
    total_tokens = Column(Integer, nullable=False, default=0)
    # PATCH0100_14: enterprise-grade USD costs (immutable at persist time)
    input_cost_usd = Column(Numeric(12, 6), nullable=False, default=0)
    output_cost_usd = Column(Numeric(12, 6), nullable=False, default=0)
    total_cost_usd = Column(Numeric(12, 6), nullable=False, default=0)
    cost_usd = Column(Numeric(12, 6), nullable=False, default=0)  # legacy compat
    pricing_version = Column(String, nullable=False, default="2026-02-18")
    pricing_snapshot = Column(Text, nullable=True)  # JSON string
    usage_missing = Column(Boolean, nullable=False, default=False)
    meta = Column("metadata", Text, nullable=True)
    created_at = Column(BigInteger, nullable=False)


class FileRequest(Base):
    __tablename__ = "file_requests"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    file_id = Column(String, index=True, nullable=False)
    requested_by_user_id = Column(String, nullable=True)
    requested_by_user_name = Column(String, nullable=True)
    status = Column(String, nullable=False, default="pending")
    created_at = Column(BigInteger, nullable=False)
    resolved_at = Column(BigInteger, nullable=True)
    resolved_by_admin_id = Column(String, nullable=True)


class PricingSnapshot(Base):
    __tablename__ = "pricing_snapshots"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False, default="public")
    provider = Column(String, index=True, nullable=False, default="openai")
    model = Column(String, index=True, nullable=False)
    input_per_1m = Column(Numeric(10, 6), nullable=False, default=0)
    output_per_1m = Column(Numeric(10, 6), nullable=False, default=0)
    currency = Column(String, nullable=False, default="USD")
    source = Column(String, nullable=True)
    fetched_at = Column(BigInteger, nullable=False)
    effective_at = Column(BigInteger, nullable=False)


class Lead(Base):
    __tablename__ = "leads"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False, default="public")
    name = Column(String, nullable=False)
    email = Column(String, nullable=False, index=True)
    company = Column(String, nullable=False)
    role = Column(String, nullable=True)
    segment = Column(String, nullable=True)
    source = Column(String, nullable=True, default="qr")
    ua = Column(String, nullable=True)
    created_at = Column(BigInteger, nullable=False)


# PATCH0100_14 — Thread ACL (multiusuários por thread)
class ThreadMember(Base):
    __tablename__ = "thread_members"
    __table_args__ = (
        UniqueConstraint("thread_id", "user_id", name="uq_thread_members_thread_user"),
        CheckConstraint("role IN ('owner','admin','member','viewer')", name="ck_thread_members_role"),
    )
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    thread_id = Column(String, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)
    role = Column(String, nullable=False)  # owner|admin|member|viewer
    created_at = Column(BigInteger, nullable=False)


class RealtimeSession(Base):
    __tablename__ = "realtime_sessions"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    thread_id = Column(String, index=True, nullable=False)
    agent_id = Column(String, nullable=True)
    agent_name = Column(String, nullable=True)
    user_id = Column(String, nullable=True)
    user_name = Column(String, nullable=True)
    model = Column(String, nullable=True)
    voice = Column(String, nullable=True)
    started_at = Column(BigInteger, nullable=False)
    ended_at = Column(BigInteger, nullable=True)
    meta = Column(Text, nullable=True)

class RealtimeEvent(Base):
    __tablename__ = "realtime_events"
    id = Column(String, primary_key=True)
    org_slug = Column(String, index=True, nullable=False)
    session_id = Column(String, index=True, nullable=False)
    thread_id = Column(String, index=True, nullable=False)
    role = Column(String, nullable=False)  # user|assistant|system
    agent_id = Column(String, nullable=True)
    agent_name = Column(String, nullable=True)
    event_type = Column(String, nullable=False)  # transcript.delta|transcript.final|response.delta|response.final|...
    content = Column(Text, nullable=True)
    created_at = Column(BigInteger, nullable=False)
    meta = Column(Text, nullable=True)

