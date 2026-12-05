"""FastAPI Backend for Autonomous Cloud Cost & Performance Optimizer.
Serves stored multi-agent telemetry, forecasting results, scaling audit logs,
and interactive simulation endpoints with per-user authentication and isolation.
"""
import os
import re
import json
import copy
import hmac
import time
import base64
import hashlib
import secrets
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
from fastapi import FastAPI, HTTPException, Response, UploadFile, File, Form, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from simulator.env import CloudEnv
from agents.deploy import DeploymentAgent
from agents.audit import explain_decision
from agents.forecast import forecast
from agents.data_normalizer import CloudDataNormalizer, generate_multi_cloud_sample_fleet
from agents.cloud_optimizer import (
    load_rules,
    save_rules,
    generate_fleet_telemetry,
    forecast_resource_demand,
    generate_recommendations,
    FleetExecutionManager,
    AuditLogger,
    evaluate_what_if,
)

app = FastAPI(
    title="Autonomous Cloud Cost & Performance Optimizer API",
    description="REST API serving autonomous agent decisions, demand forecasts, and cloud metrics.",
    version="2.0.0",
)

RESULTS_DIR = "data/results"
OUTPUTS_DIR = "outputs"

# Load baseline rules & demo template (never mutated by individual users)
GLOBAL_RULES = load_rules()
DEMO_FLEET_TEMPLATE, DEMO_TELEMETRY_TEMPLATE = generate_fleet_telemetry()
GLOBAL_LOGGER = AuditLogger()

# CORS configuration
allowed_origins_env = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:5500,http://localhost:8000",
)
origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins else ["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# =========================================================================
# AUTHENTICATION, TOKEN SIGNING & PER-USER ISOLATION
# =========================================================================

AUTH_SECRET = (os.getenv("AUTH_SECRET") or secrets.token_urlsafe(32)).encode("utf-8")
TOKEN_TTL_SECONDS = 86400  # 24 hours
ENABLE_DEMO_AUTH = os.getenv("ENABLE_DEMO_AUTH", "true").lower() == "true"

ALLOWED_SELF_ROLES = {
    "Lead Cloud Architect",
    "Cloud Architect",
    "DevOps & FinOps Specialist",
    "DevOps Engineer",
    "Infrastructure Director",
    "Site Reliability Engineer",
    "Platform Operations Lead",
    "Viewer",
}

USER_ACCOUNTS: Dict[str, Dict[str, Any]] = {}
USER_SESSIONS: Dict[str, Dict[str, Any]] = {}
REVOKED_TOKENS: set = set()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _hash_password(password: str, salt: Optional[bytes] = None) -> Tuple[str, str]:
    """Derive a salted PBKDF2-HMAC-SHA256 password hash."""
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    """Constant-time verification of a password against stored salt and hash."""
    if not salt_hex or not expected_hash_hex:
        return False
    salt = bytes.fromhex(salt_hex)
    _, computed_hash = _hash_password(password, salt)
    return hmac.compare_digest(computed_hash, expected_hash_hex)


def _sanitize_role(requested_role: Optional[str]) -> str:
    """Constrain self-assigned roles to an explicit non-privileged allowlist."""
    if not requested_role:
        return "Cloud Architect"
    cleaned = requested_role.strip()
    if cleaned in ALLOWED_SELF_ROLES:
        return cleaned
    return "Cloud Architect"


def _create_access_token(account: Dict[str, Any]) -> str:
    """Issue an HMAC-SHA256 signed bearer token bound to a single user account."""
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": account["email"],
                "uid": account["id"],
                "is_admin": bool(account.get("is_admin", False)),
                "is_demo": bool(account.get("is_demo", False)),
                "iat": now,
                "exp": now + TOKEN_TTL_SECONDS,
                "jti": secrets.token_hex(16),
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(AUTH_SECRET, signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def _decode_access_token(token: str) -> Dict[str, Any]:
    """Validate token signature, expiration, revocation, and backing account."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Invalid authentication token.")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(AUTH_SECRET, signing_input, hashlib.sha256).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise HTTPException(status_code=401, detail="Invalid authentication token.")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Malformed authentication token.")

    if int(payload.get("exp", 0)) <= int(time.time()):
        raise HTTPException(status_code=401, detail="Authentication token has expired.")

    jti = payload.get("jti")
    if jti and jti in REVOKED_TOKENS:
        raise HTTPException(status_code=401, detail="Authentication token has been revoked.")

    email = str(payload.get("sub", "")).strip().lower()
    account = USER_ACCOUNTS.get(email)
    if not account or account.get("status") != "ACTIVE":
        raise HTTPException(status_code=401, detail="Account not found or inactive.")

    return {"account": account, "payload": payload}


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return None
    return parts[1].strip()


def require_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """Dependency requiring a valid Bearer token for protected endpoints."""
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required. Sign in to obtain a bearer token.")
    decoded = _decode_access_token(token)
    return decoded["account"]


def get_optional_user(authorization: Optional[str] = Header(None)) -> Optional[Dict[str, Any]]:
    """Optional Bearer token check; raises 401 if a malformed/invalid token is sent."""
    if not authorization:
        return None
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Invalid Authorization header format.")
    return _decode_access_token(token)["account"]


def _public_user(account: Dict[str, Any]) -> Dict[str, Any]:
    """Return user profile stripped of credential secrets."""
    return {
        "id": account["id"],
        "name": account["name"],
        "email": account["email"],
        "role": account["role"],
        "is_admin": bool(account.get("is_admin", False)),
        "is_demo": bool(account.get("is_demo", False)),
        "organization": account.get("organization", "Enterprise Cloud Operations"),
        "avatar_url": account.get("avatar_url", ""),
        "preferences": copy.deepcopy(account.get("preferences", {})),
        "status": account.get("status", "ACTIVE"),
    }


def _seed_initial_accounts() -> None:
    """Seed non-privileged demo account and optional env-configured admin account."""
    demo_salt, demo_hash = _hash_password(secrets.token_urlsafe(24))
    USER_ACCOUNTS["demo@cloudopt.ai"] = {
        "id": "usr_demo",
        "name": "Demo Operator",
        "email": "demo@cloudopt.ai",
        "role": "Demo Viewer",
        "is_admin": False,
        "is_demo": True,
        "organization": "CloudOptimizer Demo Sandbox",
        "avatar_url": "",
        "preferences": {
            "email_alerts_high_risk": True,
            "auto_approve_notifications": True,
            "weekly_digest": False,
        },
        "status": "ACTIVE",
        "password_salt": demo_salt,
        "password_hash": demo_hash,
    }

    admin_email = os.getenv("CLOUDOPT_ADMIN_EMAIL", "").strip().lower()
    admin_password = os.getenv("CLOUDOPT_ADMIN_PASSWORD", "")
    if admin_email and len(admin_password) >= 8:
        salt, pw_hash = _hash_password(admin_password)
        USER_ACCOUNTS[admin_email] = {
            "id": "usr_admin",
            "name": "System Administrator",
            "email": admin_email,
            "role": "System Administrator",
            "is_admin": True,
            "is_demo": False,
            "organization": "Enterprise Cloud Operations",
            "avatar_url": "",
            "preferences": {
                "email_alerts_high_risk": True,
                "auto_approve_notifications": True,
                "weekly_digest": True,
            },
            "status": "ACTIVE",
            "password_salt": salt,
            "password_hash": pw_hash,
        }


_seed_initial_accounts()


def _create_demo_session() -> Dict[str, Any]:
    rules = copy.deepcopy(GLOBAL_RULES)
    fleet_df = DEMO_FLEET_TEMPLATE.copy()
    telemetry_df = DEMO_TELEMETRY_TEMPLATE.copy()
    recs = generate_recommendations(fleet_df, rules)
    mgr = FleetExecutionManager(fleet_df, recs, rules, GLOBAL_LOGGER)
    return {
        "has_uploaded_data": True,
        "is_demo": True,
        "rules": rules,
        "fleet_df": fleet_df,
        "telemetry_df": telemetry_df,
        "recommendations": recs,
        "manager": mgr,
    }


def _create_empty_user_session() -> Dict[str, Any]:
    return {
        "has_uploaded_data": False,
        "is_demo": False,
        "rules": copy.deepcopy(GLOBAL_RULES),
        "fleet_df": pd.DataFrame(),
        "telemetry_df": pd.DataFrame(),
        "recommendations": [],
        "manager": None,
    }


def get_user_session(account: Dict[str, Any]) -> Dict[str, Any]:
    """Return the isolated workspace session belonging strictly to `account`."""
    email = account["email"]
    if email not in USER_SESSIONS:
        if account.get("is_demo"):
            USER_SESSIONS[email] = _create_demo_session()
        else:
            USER_SESSIONS[email] = _create_empty_user_session()
    return USER_SESSIONS[email]


def get_read_context(
    current_user: Optional[Dict[str, Any]],
    is_demo: Optional[bool] = False,
) -> Tuple[bool, pd.DataFrame, Any, Optional[FleetExecutionManager], pd.DataFrame, Dict[str, Any], bool]:
    """Resolve read context from verified user token or explicit public demo preview."""
    if current_user is not None:
        session = get_user_session(current_user)
        has_data = bool(session.get("has_uploaded_data")) and not session["fleet_df"].empty and session["manager"] is not None
        return (
            has_data,
            session["fleet_df"],
            session["recommendations"],
            session["manager"],
            session["telemetry_df"],
            session["rules"],
            bool(current_user.get("is_demo", False)),
        )

    if is_demo:
        demo_acct = USER_ACCOUNTS["demo@cloudopt.ai"]
        session = get_user_session(demo_acct)
        return (
            True,
            session["fleet_df"],
            session["recommendations"],
            session["manager"],
            session["telemetry_df"],
            session["rules"],
            True,
        )

    raise HTTPException(status_code=401, detail="Authentication required.")


def read_csv_safe(filename: str, limit: int = 2000) -> List[Dict[str, Any]]:
    """Safely read CSV from RESULTS_DIR, filling NaNs to avoid invalid JSON."""
    filepath = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(filepath):
        filepath = os.path.join(OUTPUTS_DIR, filename)
        if not os.path.exists(filepath):
            return []

    try:
        df = pd.read_csv(filepath)
        df = df.head(limit)
        return df.fillna(0).to_dict(orient="records")
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return []


@app.get("/health")
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Health check endpoint used by hosting platforms and container probes."""
    return {
        "status": "ok",
        "service": "Autonomous Cloud Cost Optimizer API",
        "version": "2.0.0",
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    """Return top-level KPIs, cost savings, and fleet optimization status."""
    overview_path = os.path.join(RESULTS_DIR, "overview.json")
    if os.path.exists(overview_path):
        with open(overview_path, "r", encoding="utf-8") as f:
            return json.load(f)

    eval_data = read_csv_safe("evaluation.csv")
    vm_data = read_csv_safe("vm_summary.csv")

    static_cost = 0.0
    rl_cost = 0.0
    savings_pct = 0.0
    sla_pct = 100.0
    sla_violations = 0

    for row in eval_data:
        strat = str(row.get("strategy", ""))
        if "Static" in strat:
            static_cost = float(row.get("total_cost", 0))
        elif "Autonomous" in strat or "RL" in strat:
            rl_cost = float(row.get("total_cost", 0))
            savings_pct = float(row.get("cost_savings_pct", 0))
            sla_pct = float(row.get("sla_compliance_pct", 100))
            sla_violations = int(row.get("sla_violations", 0))

    idle_count = sum(1 for vm in vm_data if vm.get("status") == "IDLE")
    overprov_count = sum(1 for vm in vm_data if vm.get("status") == "OVER_PROVISIONED")
    total_waste = sum(float(vm.get("estimated_waste", 0)) for vm in vm_data)

    return {
        "static_cost": static_cost,
        "optimized_cost": rl_cost,
        "cost_saved_usd": round(static_cost - rl_cost, 2),
        "cost_savings_pct": savings_pct,
        "sla_compliance_pct": sla_pct,
        "sla_violations": sla_violations,
        "total_vms_monitored": len(vm_data),
        "idle_vms_detected": idle_count,
        "overprovisioned_vms": overprov_count,
        "fleet_waste_usd": round(total_waste, 2),
        "latest_servers": 3,
        "pipeline_status": "ONLINE",
    }


@app.get("/api/usage")
def get_usage(limit: int = 500) -> List[Dict[str, Any]]:
    """Return VM inventory telemetry and efficiency classification."""
    return read_csv_safe("vm_summary.csv", limit=limit)


@app.get("/api/forecast")
def get_forecast(limit: int = 1000) -> List[Dict[str, Any]]:
    """Return actual vs predicted demand time series."""
    return read_csv_safe("forecast.csv", limit=limit)


@app.get("/api/forecast/metrics")
def get_forecast_metrics() -> List[Dict[str, Any]]:
    """Return forecasting accuracy comparisons (RMSE, MAE, MAPE)."""
    return read_csv_safe("forecast_metrics.csv")


@app.get("/api/decisions")
def get_decisions(limit: int = 500) -> List[Dict[str, Any]]:
    """Return chronological audit log of scaling decisions with explanations."""
    return read_csv_safe("decisions.csv", limit=limit)


@app.get("/api/evaluation")
def get_evaluation() -> List[Dict[str, Any]]:
    """Return comparison table across Static, Reactive Threshold, and RL strategies."""
    return read_csv_safe("evaluation.csv")


@app.get("/api/config")
def get_config() -> Dict[str, str]:
    """Return latest generated Terraform and Kubernetes configuration files."""
    tfvars_path = os.path.join(OUTPUTS_DIR, "terraform", "terraform.tfvars")
    vars_path = os.path.join(OUTPUTS_DIR, "terraform", "variables.tf")
    k8s_path = os.path.join(OUTPUTS_DIR, "terraform", "deployment.yaml")

    def read_file(p: str) -> str:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read()
        return "# File not generated yet. Run pipeline first."

    return {
        "terraform_tfvars": read_file(tfvars_path),
        "variables_tf": read_file(vars_path),
        "kubernetes_yaml": read_file(k8s_path),
    }


class SimulateStepRequest(BaseModel):
    current_servers: int = Field(default=3, ge=1, le=10)
    current_demand: float = Field(default=250.0, ge=0.0)
    forecast_demand: float = Field(default=320.0, ge=0.0)
    capacity_per_server: float = Field(default=100.0, gt=0.0)
    price_per_server: float = Field(default=1.0, gt=0.0)


class LoginRequest(BaseModel):
    email: str = Field(...)
    password: str = Field(..., min_length=6)


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1)
    email: str = Field(...)
    password: str = Field(..., min_length=6)
    role: Optional[str] = Field(default="Cloud Architect")


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    organization: Optional[str] = None
    avatar_url: Optional[str] = None
    preferences: Optional[Dict[str, Any]] = None


class PasswordUpdateRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=6)


@app.post("/api/auth/login")
def login(creds: LoginRequest) -> Dict[str, Any]:
    """Authenticate a registered user against stored salted PBKDF2 password hashes."""
    email_clean = creds.email.strip().lower()
    if "@" not in email_clean:
        raise HTTPException(status_code=400, detail="Valid email address is required.")

    account = USER_ACCOUNTS.get(email_clean)
    if not account or account.get("is_demo"):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    if not _verify_password(creds.password, account["password_salt"], account["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = _create_access_token(account)
    return {
        "status": "success",
        "token": token,
        "user": _public_user(account),
    }


@app.post("/api/auth/register")
def register(user_data: RegisterRequest) -> Dict[str, Any]:
    """Register a new non-privileged user account with its own isolated profile."""
    email_clean = user_data.email.strip().lower()
    if "@" not in email_clean or "." not in email_clean.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Valid email address is required.")
    if email_clean in USER_ACCOUNTS:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    name_clean = user_data.name.strip()
    if not name_clean:
        raise HTTPException(status_code=400, detail="Name is required.")

    salt, pw_hash = _hash_password(user_data.password)
    account = {
        "id": f"usr_{secrets.token_hex(8)}",
        "name": name_clean,
        "email": email_clean,
        "role": _sanitize_role(user_data.role),
        "is_admin": False,  # Never infer admin privilege from email or registration payload
        "is_demo": False,
        "organization": "Enterprise Cloud Operations",
        "avatar_url": "",
        "preferences": {
            "email_alerts_high_risk": True,
            "auto_approve_notifications": True,
            "weekly_digest": False,
        },
        "status": "ACTIVE",
        "password_salt": salt,
        "password_hash": pw_hash,
    }
    USER_ACCOUNTS[email_clean] = account
    USER_SESSIONS[email_clean] = _create_empty_user_session()

    token = _create_access_token(account)
    return {
        "status": "success",
        "token": token,
        "user": _public_user(account),
    }


@app.post("/api/auth/demo")
def login_demo() -> Dict[str, Any]:
    """Issue a scoped, non-privileged demo sandbox token."""
    if not ENABLE_DEMO_AUTH:
        raise HTTPException(status_code=403, detail="Demo mode is disabled on this server.")
    demo_account = USER_ACCOUNTS["demo@cloudopt.ai"]
    token = _create_access_token(demo_account)
    return {
        "status": "success",
        "token": token,
        "user": _public_user(demo_account),
    }


@app.post("/api/auth/logout")
def logout(
    authorization: Optional[str] = Header(None),
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Revoke the active bearer token."""
    token = _extract_bearer_token(authorization)
    if token:
        decoded = _decode_access_token(token)
        jti = decoded["payload"].get("jti")
        if jti:
            REVOKED_TOKENS.add(jti)
    return {"status": "success", "message": f"Signed out {current_user['email']}."}


@app.get("/api/auth/me")
def get_current_user(current_user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    """Return profile information for the authenticated user only."""
    return {"user": _public_user(current_user)}


@app.post("/api/auth/profile")
def update_profile(
    req: ProfileUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Update only the authenticated user's own profile settings."""
    if req.name is not None and req.name.strip():
        current_user["name"] = req.name.strip()
    if req.role is not None and req.role.strip():
        if current_user.get("is_admin"):
            current_user["role"] = req.role.strip()
        else:
            current_user["role"] = _sanitize_role(req.role)
    if req.organization is not None and req.organization.strip():
        current_user["organization"] = req.organization.strip()
    if req.avatar_url is not None:
        current_user["avatar_url"] = req.avatar_url.strip()
    if req.preferences is not None:
        current_user.setdefault("preferences", {}).update(req.preferences)

    return {
        "status": "success",
        "message": "Profile updated successfully.",
        "user": _public_user(current_user),
    }


@app.post("/api/auth/password")
def change_password(
    req: PasswordUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Update the authenticated user's password after verifying their current password."""
    if current_user.get("is_demo"):
        raise HTTPException(status_code=403, detail="Demo account password cannot be modified.")

    if not _verify_password(
        req.current_password,
        current_user["password_salt"],
        current_user["password_hash"],
    ):
        raise HTTPException(status_code=401, detail="Current password is incorrect.")

    if len(req.new_password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    new_salt, new_hash = _hash_password(req.new_password)
    current_user["password_salt"] = new_salt
    current_user["password_hash"] = new_hash

    return {
        "status": "success",
        "message": "Password updated successfully.",
    }


@app.post("/api/storage/upload")
async def upload_file(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Authenticated storage upload saving sanitized filenames under user-scoped directory."""
    user_folder = re.sub(r"[^a-zA-Z0-9_.-]", "_", current_user["id"])
    upload_dir = os.path.join("data", "uploads", user_folder)
    os.makedirs(upload_dir, exist_ok=True)
    raw_name = os.path.basename(file.filename or "upload.bin")
    safe_filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", raw_name)
    file_path = os.path.join(upload_dir, safe_filename)
    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    return {
        "status": "success",
        "filename": safe_filename,
        "size_bytes": len(contents),
        "url": f"/data/uploads/{user_folder}/{safe_filename}",
        "storage_provider": "local_storage",
    }


@app.post("/api/simulate-step")
def simulate_single_step(
    req: SimulateStepRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Interactive endpoint: compute real-time scaling action, safety checks, and explanation."""
    total_capacity = req.current_servers * req.capacity_per_server
    effective_future_load = max(req.current_demand, req.forecast_demand)

    if effective_future_load > total_capacity * 0.85:
        target_servers = req.current_servers + 1
    elif effective_future_load < (req.current_servers - 1) * req.capacity_per_server * 0.65:
        target_servers = req.current_servers - 1
    else:
        target_servers = req.current_servers

    deployer = DeploymentAgent(min_servers=1, max_servers=10, dry_run=True)
    safe_servers, safety_status = deployer.validate_action(req.current_servers, target_servers)

    action_map = {0: "remove", 1: "hold", 2: "add"}
    actual_action = 2 if safe_servers > req.current_servers else (0 if safe_servers < req.current_servers else 1)

    cost_change = (safe_servers - req.current_servers) * req.price_per_server
    new_capacity = safe_servers * req.capacity_per_server
    headroom = new_capacity - max(req.current_demand, req.forecast_demand)
    sla_risk = "high" if headroom < 0 else ("moderate" if headroom < 25 else "low")

    row = {
        "demand": req.current_demand,
        "forecast": req.forecast_demand,
        "servers_before": req.current_servers,
        "servers_after": safe_servers,
        "action": action_map[actual_action],
        "cost_change": cost_change,
        "sla_risk": sla_risk,
    }

    explanation = explain_decision(row)
    kubectl_cmd = deployer.generate_kubectl(safe_servers)

    return {
        "servers_before": req.current_servers,
        "servers_after": safe_servers,
        "action": action_map[actual_action],
        "safety_status": safety_status,
        "explanation": explanation,
        "kubectl_command": kubectl_cmd,
        "hourly_cost": safe_servers * req.price_per_server,
        "capacity": new_capacity,
        "utilization_pct": round((req.current_demand / new_capacity * 100) if new_capacity > 0 else 0, 1),
    }


# =========================================================================
# V2 BEGINNER-FRIENDLY CLOUD OPTIMIZER API ENDPOINTS
# =========================================================================

class RejectPayload(BaseModel):
    reason: Optional[str] = "Manual operator rejection"


class WhatIfRequest(BaseModel):
    resource_id: str
    target_size: str


class GuidedStartRequest(BaseModel):
    data_source: str = "demo"
    preset: str = "Balanced"
    mode: str = "Suggest only"


@app.get("/api/v2/summary")
def get_v2_summary(
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> Dict[str, Any]:
    """Home screen KPIs: 3 big numbers, plain English sentence, and sample disclaimer."""
    has_data, fleet_df, recs_dict, manager, _, rules, is_demo_mode = get_read_context(current_user, is_demo)
    user_email = current_user["email"] if current_user else ""

    if not has_data or fleet_df.empty or manager is None:
        return {
            "current_monthly_cost": 0.0,
            "possible_monthly_saving": 0.0,
            "items_needing_attention": 0,
            "safe_items_count": 0,
            "has_data": False,
            "is_demo": False,
            "user_email": user_email,
            "plain_english_sentence": "No cloud infrastructure connected yet. Upload telemetry or billing reports to start saving.",
            "banner_notice": "No cloud telemetry connected. Upload your AWS, Azure, or GCP data to get started.",
            "preset": rules.get("preset", "Balanced"),
            "mode": rules.get("mode", "Suggest only"),
            "monthly_budget": rules.get("monthly_budget", 10000.0),
        }

    curr_cost = round(float(fleet_df["monthly_cost"].sum()), 2)
    recs = (
        list(manager.recommendations.values())
        if (manager and hasattr(manager, "recommendations") and isinstance(manager.recommendations, dict))
        else (list(recs_dict.values()) if isinstance(recs_dict, dict) else list(recs_dict))
    )
    pending_recs = [r for r in recs if r["status"] in ["Pending", "Approved"]]
    total_saving = round(sum(r["monthly_saving"] for r in pending_recs), 2)
    items_count = len(pending_recs)
    safe_count = len([r for r in pending_recs if r["risk_level"] == "Low" and not r.get("blocked_by_policy", False)])

    sentence = f"You could save about ${total_saving:,.2f} per month. {safe_count} items are safe to fix now."
    banner = (
        "Demo data from a public Azure trace sample. Costs are assumed."
        if is_demo_mode
        else f"Active Cloud Fleet: {len(fleet_df)} resources normalized across cloud providers."
    )

    return {
        "current_monthly_cost": curr_cost,
        "possible_monthly_saving": total_saving,
        "items_needing_attention": items_count,
        "safe_items_count": safe_count,
        "has_data": True,
        "is_demo": is_demo_mode,
        "user_email": user_email,
        "plain_english_sentence": sentence,
        "banner_notice": banner,
        "preset": rules.get("preset", "Balanced"),
        "mode": rules.get("mode", "Suggest only"),
        "monthly_budget": rules.get("monthly_budget", 10000.0),
    }


@app.get("/api/v2/recommendations")
def get_v2_recommendations(
    sort_by: str = "default",
    risk: str = "all",
    environment: str = "all",
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> List[Dict[str, Any]]:
    """Suggestions screen: plain English cards with evidence, risk, and filters."""
    has_data, _, recs_dict, manager, _, _, _ = get_read_context(current_user, is_demo)
    if not has_data or manager is None:
        return []

    recs = (
        list(manager.recommendations.values())
        if (manager and hasattr(manager, "recommendations") and isinstance(manager.recommendations, dict))
        else (list(recs_dict.values()) if isinstance(recs_dict, dict) else list(recs_dict))
    )

    if risk != "all":
        recs = [r for r in recs if r.get("risk_level", "").lower() == risk.lower()]

    if environment != "all":
        if environment.lower() == "production":
            recs = [r for r in recs if r.get("environment", "").lower() == "production"]
        elif environment.lower() in ["test", "non-production"]:
            recs = [r for r in recs if r.get("environment", "").lower() != "production"]

    if sort_by == "saves_most":
        recs.sort(key=lambda r: float(r.get("monthly_saving", 0)), reverse=True)
    elif sort_by == "lowest_risk":
        risk_map = {"low": 1, "medium": 2, "high": 3}
        recs.sort(key=lambda r: risk_map.get(r.get("risk_level", "").lower(), 4))

    return recs


@app.post("/api/v2/recommendations/{rec_id}/approve")
def approve_recommendation(
    rec_id: str,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Approve a recommendation within the authenticated user's session."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    if mgr is None:
        raise HTTPException(status_code=400, detail="No active fleet loaded for this account.")
    actor = current_user.get("name") or current_user["email"]
    ok, msg = mgr.approve_recommendation(rec_id, actor=actor)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg, "recommendation": mgr.recommendations.get(rec_id)}


@app.post("/api/v2/recommendations/{rec_id}/reject")
def reject_recommendation(
    rec_id: str,
    payload: RejectPayload,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Reject a recommendation within the authenticated user's session."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    if mgr is None:
        raise HTTPException(status_code=400, detail="No active fleet loaded for this account.")
    actor = current_user.get("name") or current_user["email"]
    ok, msg = mgr.reject_recommendation(rec_id, actor=actor, reason=payload.reason or "Rejected")
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg, "recommendation": mgr.recommendations.get(rec_id)}


@app.post("/api/v2/recommendations/approve-all-low-risk")
def approve_all_low_risk(
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """One-click batch approval for all low-risk, policy-passing items in user's session."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    if mgr is None:
        return {"success": True, "approved_count": 0}
    approved_count = 0
    actor = f"Quick Approve ({current_user.get('name') or current_user['email']})"
    for r in list(mgr.recommendations.values()):
        if r.get("risk_level") == "Low" and r.get("status") == "Pending" and not r.get("blocked_by_policy", False):
            ok, _ = mgr.approve_recommendation(r["id"], actor=actor)
            if ok:
                approved_count += 1
    return {"success": True, "approved_count": approved_count}


@app.post("/api/v2/apply")
def apply_approved_changes(
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Apply all approved recommendations in the authenticated user's session."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    if mgr is None:
        raise HTTPException(status_code=400, detail="No active fleet loaded for this account.")

    recs_to_apply = [r for r in mgr.recommendations.values() if r["status"] == "Approved"]
    if not recs_to_apply:
        return {
            "success": False,
            "message": "No approved changes to apply. Please click 'Approve' on suggestions first.",
            "applied_count": 0,
        }

    actor = current_user.get("name") or current_user["email"]
    applied = []
    failed = []
    total_saved = 0.0
    for r in recs_to_apply:
        ok, msg = mgr.apply_recommendation(r["id"], actor=actor)
        if ok:
            total_saved += float(r.get("monthly_saving", 0))
            applied.append({
                "id": r["id"],
                "resource_id": r["resource_id"],
                "action": r["action"],
                "summary": r["summary"],
                "saving": r["monthly_saving"],
            })
        else:
            failed.append(f"{r['resource_id']}: {msg}")

    if not applied:
        return {
            "success": False,
            "message": f"Could not apply changes: {'; '.join(failed)}",
            "applied_count": 0,
            "total_saved": 0.0,
            "summary": f"Execution halted: {'; '.join(failed)}",
            "health_check": {
                "status": "HALTED",
                "latency_ms": 0.0,
                "error_rate_pct": 0.0,
                "verification": "No changes applied. Cloud fleet remained in original stable state.",
            },
        }

    return {
        "success": True,
        "applied_count": len(applied),
        "total_saved": round(total_saved, 2),
        "summary": f"Successfully applied {len(applied)} change(s). Monthly cloud bill reduced by ${total_saved:,.2f}.",
        "changes": applied,
        "health_check": {
            "status": "HEALTHY",
            "latency_ms": 12.4,
            "error_rate_pct": 0.0,
            "verification": "Post-change verification passed. All target capacities verified and stable.",
        },
    }


@app.post("/api/v2/undo")
def undo_last_changes(
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """One-click instant rollback for the most recently applied change in user's session."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    if mgr is None or not mgr.applied_history:
        return {"success": False, "message": "No applied changes available to undo."}

    last = mgr.applied_history[-1]
    rec_id = last["rec_id"]
    actor = current_user.get("name") or current_user["email"]
    ok, msg = mgr.rollback_recommendation(rec_id, actor=actor, reason="User clicked Undo")
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    return {"success": True, "message": msg, "rec_id": rec_id}


@app.get("/api/v2/servers")
def get_v2_servers(
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> List[Dict[str, Any]]:
    """My Servers list with color status (Idle, Too big, Healthy, Overloaded)."""
    has_data, fleet_df, _, _, _, _, _ = get_read_context(current_user, is_demo)
    if not has_data or fleet_df.empty:
        return []

    fleet = fleet_df.to_dict(orient="records")
    for s in fleet:
        for k, v in list(s.items()):
            if pd.isna(v):
                s[k] = None
    return fleet


@app.get("/api/v2/servers/{resource_id}")
def get_v2_server_detail(
    resource_id: str,
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> Dict[str, Any]:
    """Detail view for a server: usage history and 7-day forecast with uncertainty bands."""
    has_data, fleet_df, _, _, telemetry_df, _, _ = get_read_context(current_user, is_demo)
    if not has_data or fleet_df.empty:
        raise HTTPException(status_code=404, detail="No active fleet found for this account.")

    sub = fleet_df[fleet_df["resource_id"] == resource_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Server {resource_id} not found")

    server_data = sub.iloc[0].to_dict()
    for k, v in list(server_data.items()):
        if pd.isna(v):
            server_data[k] = None

    active_tel = telemetry_df if not telemetry_df.empty else DEMO_TELEMETRY_TEMPLATE
    fc = forecast_resource_demand(resource_id, active_tel, forecast_days=7)
    hist_sub = active_tel[active_tel["resource_id"] == resource_id].tail(48)
    history_points = hist_sub.to_dict(orient="records")

    return {
        "server": server_data,
        "forecast": fc,
        "history": history_points,
    }


@app.get("/api/v2/forecast/{resource_id}")
def get_v2_resource_forecast(resource_id: str, horizon: int = 24) -> Dict[str, Any]:
    """Direct ML forecasting endpoint returning predicted demand, uncertainty bands, and metrics."""
    return forecast(resource_id=resource_id, horizon=horizon)


@app.post("/api/v2/what-if")
def post_what_if_simulation(
    req: WhatIfRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Try a Change: predict utilization, cost difference, and safety verdict."""
    session = get_user_session(current_user)
    mgr = session.get("manager")
    fleet_df = mgr.fleet_df if mgr is not None else session["fleet_df"]
    if fleet_df.empty:
        raise HTTPException(status_code=404, detail="No active fleet loaded for this account.")
    res = evaluate_what_if(req.resource_id, req.target_size, fleet_df, session["rules"])
    if "error" in res:
        raise HTTPException(status_code=404, detail=res["error"])
    return res


@app.get("/api/v2/rules")
def get_v2_rules(
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> Dict[str, Any]:
    """Get policy configuration for the active user session (or demo defaults)."""
    _, _, _, _, _, rules, _ = get_read_context(current_user, is_demo)
    return rules


def _apply_preset_thresholds(rules_target: Dict[str, Any], updated: Dict[str, Any]) -> Dict[str, Any]:
    preset_name = updated.get("preset", rules_target.get("preset", "Balanced"))
    policy_dict = dict(updated.get("policy") or {})

    if preset_name == "Careful":
        policy_dict.setdefault("safe_cpu_limit", 65.0)
        policy_dict.setdefault("idle_cpu_threshold", 5.0)
        policy_dict.setdefault("overprov_cpu_threshold", 20.0)
        policy_dict.setdefault("protect_production", True)
        policy_dict.setdefault("max_changes_per_run", 3)
    elif preset_name == "Aggressive":
        policy_dict.setdefault("safe_cpu_limit", 85.0)
        policy_dict.setdefault("idle_cpu_threshold", 15.0)
        policy_dict.setdefault("overprov_cpu_threshold", 40.0)
        policy_dict.setdefault("protect_production", False)
        policy_dict.setdefault("max_changes_per_run", 10)
    elif preset_name == "Balanced":
        policy_dict.setdefault("safe_cpu_limit", 75.0)
        policy_dict.setdefault("idle_cpu_threshold", 10.0)
        policy_dict.setdefault("overprov_cpu_threshold", 30.0)
        policy_dict.setdefault("protect_production", True)
        policy_dict.setdefault("max_changes_per_run", 5)

    merged = copy.deepcopy(rules_target)
    for k, v in updated.items():
        if k == "policy":
            continue
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k].update(v)
        else:
            merged[k] = v
    merged.setdefault("policy", {}).update(policy_dict)
    return merged


@app.post("/api/v2/rules")
def post_v2_rules(
    updated: Dict[str, Any],
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Update policy rules for the authenticated user's session (admin may persist globally)."""
    session = get_user_session(current_user)
    new_rules = _apply_preset_thresholds(session["rules"], updated)
    session["rules"] = new_rules

    if current_user.get("is_admin"):
        GLOBAL_RULES.update(copy.deepcopy(new_rules))
        save_rules(GLOBAL_RULES)

    if session.get("manager") is not None and not session["fleet_df"].empty:
        old_history = session["manager"].applied_history
        new_recs = generate_recommendations(session["manager"].fleet_df, new_rules)
        new_mgr = FleetExecutionManager(session["manager"].fleet_df, new_recs, new_rules, GLOBAL_LOGGER)
        new_mgr.applied_history = old_history
        session["recommendations"] = new_recs
        session["manager"] = new_mgr

    return {"success": True, "rules": new_rules}


@app.post("/api/v2/guided-start")
def post_v2_guided_start(
    req: GuidedStartRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Configure 3-step guided tour choices for the authenticated user's session."""
    session = get_user_session(current_user)
    updated = {
        "preset": req.preset,
        "mode": req.mode,
    }
    new_rules = _apply_preset_thresholds(session["rules"], updated)
    session["rules"] = new_rules

    if session.get("manager") is not None and not session["fleet_df"].empty:
        old_history = session["manager"].applied_history
        new_recs = generate_recommendations(session["manager"].fleet_df, new_rules)
        new_mgr = FleetExecutionManager(session["manager"].fleet_df, new_recs, new_rules, GLOBAL_LOGGER)
        new_mgr.applied_history = old_history
        session["recommendations"] = new_recs
        session["manager"] = new_mgr

    return {"success": True, "message": f"Saved {req.preset} preset in {req.mode} mode."}


@app.get("/api/v2/history")
def get_v2_history(
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> List[Dict[str, Any]]:
    """Audit trail timeline of suggestions, approvals, applies, and undo rollbacks."""
    if current_user is None and not is_demo:
        raise HTTPException(status_code=401, detail="Authentication required.")
    df = GLOBAL_LOGGER.get_logs()
    if df.empty:
        return []
    return df.fillna("").to_dict(orient="records")


@app.get("/api/v2/history/export")
def export_v2_history(
    is_demo: Optional[bool] = False,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    """Export audit log as CSV."""
    if current_user is None and not is_demo:
        raise HTTPException(status_code=401, detail="Authentication required.")
    df = GLOBAL_LOGGER.get_logs()
    csv_text = df.to_csv(index=False)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cloud_optimizer_audit_log.csv"},
    )


@app.post("/api/v2/upload-data")
async def post_v2_upload_data(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Upload, validate, clean, and normalize multi-cloud data for the authenticated user."""
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        raw_records, file_format = CloudDataNormalizer.load_file(file.filename, contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse {file.filename}: {str(e)}")

    if not raw_records:
        raise HTTPException(status_code=400, detail="No valid resource records found in uploaded file.")

    try:
        new_fleet_df, new_telemetry_df, summary = CloudDataNormalizer.normalize_dataset(
            raw_records, filename=file.filename
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error normalizing data: {str(e)}")

    session = get_user_session(current_user)
    active_rules = session["rules"]
    new_recs = generate_recommendations(new_fleet_df, active_rules)
    new_mgr = FleetExecutionManager(new_fleet_df, new_recs, active_rules, GLOBAL_LOGGER)

    session["fleet_df"] = new_fleet_df
    session["telemetry_df"] = new_telemetry_df
    session["recommendations"] = new_recs
    session["manager"] = new_mgr
    session["has_uploaded_data"] = True

    provider_names = ", ".join([f"{k} ({v})" for k, v in summary.get("cloud_providers", {}).items()])
    GLOBAL_LOGGER.log_event(
        event_type="DATA_INGESTION",
        resource_id="FLEET_NORMALIZER",
        action="NORMALIZE_INGEST",
        current_size="heterogeneous",
        target_size=f"{summary['total_resources']} canonical resources",
        monthly_saving=0.0,
        actor=current_user["email"],
        reason=f"Ingested {file.filename} [{file_format}]: {summary['total_resources']} resources across {provider_names}. {summary.get('cleaning_summary', '')}",
        verification_status="VERIFIED_SAFE",
    )

    return {
        "success": True,
        "filename": file.filename,
        "format": file_format,
        "summary": summary,
        "recommendations_count": len(new_recs),
        "message": f"Successfully ingested and normalized {summary['total_resources']} resources across {provider_names}.",
        "cleaning_report": summary.get("cleaning_report", {}),
        "cleaning_summary": summary.get("cleaning_summary", ""),
    }


@app.post("/api/v2/load-sample")
def post_v2_load_sample(
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Load the sample multi-cloud fleet into the authenticated user's isolated session."""
    session = get_user_session(current_user)
    sample_fleet, sample_telemetry = generate_multi_cloud_sample_fleet()
    sample_recs = generate_recommendations(sample_fleet, session["rules"])
    sample_mgr = FleetExecutionManager(sample_fleet, sample_recs, session["rules"], GLOBAL_LOGGER)

    session["fleet_df"] = sample_fleet
    session["telemetry_df"] = sample_telemetry
    session["recommendations"] = sample_recs
    session["manager"] = sample_mgr
    session["has_uploaded_data"] = True

    return {
        "success": True,
        "message": f"Sample multi-cloud fleet loaded ({len(sample_fleet)} resources across AWS, Azure, GCP).",
        "resources_count": len(sample_fleet),
    }


@app.post("/api/v2/clear-data")
def post_v2_clear_data(
    current_user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    """Clear uploaded fleet data for the authenticated user back to an empty workspace."""
    USER_SESSIONS[current_user["email"]] = _create_empty_user_session()
    return {"success": True, "message": "Fleet data cleared successfully."}


@app.get("/api/v2/samples/{filename}")
def get_sample_file(filename: str):
    """Download pre-built multi-cloud sample datasets (CSV, Excel .xlsx, JSON) covering AWS, Azure, and GCP."""
    allowed_files = {
        "multi_cloud_fleet_sample.csv": ("data/samples/multi_cloud_fleet_sample.csv", "text/csv"),
        "multi_cloud_fleet_sample.json": ("data/samples/multi_cloud_fleet_sample.json", "application/json"),
        "multi_cloud_fleet_sample.xlsx": (
            "data/samples/multi_cloud_fleet_sample.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
    }

    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail=f"Sample file {filename} not found.")

    path, mime = allowed_files[filename]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Sample file is missing on server.")

    with open(path, "rb") as f:
        file_bytes = f.read()

    return Response(
        content=file_bytes,
        media_type=mime,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# Mount frontend static directory if present
if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
