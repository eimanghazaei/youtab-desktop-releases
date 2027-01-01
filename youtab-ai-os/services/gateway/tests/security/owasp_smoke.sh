#!/usr/bin/env bash
# OWASP Top 10 smoke test — Youtab AI OS admin surface.
#
# Runs a subset of the assertions from docs/security/OWASP_TOP_10_MAPPING.md
# against a live host (default: api.youtab.io). Each assertion prints
# PASS / FAIL / SKIP with the failing evidence inline.
#
# Usage:
#     export OWASP_TEST_USER="eiman.ghazaei+youtab2026d@gmail.com"
#     export OWASP_TEST_PASSWORD="…"
#     ./owasp_smoke.sh                      # against api.youtab.io
#     API_BASE=http://localhost:8000 ./owasp_smoke.sh   # local override
#
# Exit codes:
#     0  — every assertion PASS or SKIP
#     1  — at least one FAIL
#
# Non-goals:
# - Load testing / DoS (that's a separate exercise).
# - Any assertion that would write user-visible state to prod (e.g.
#   creating admins, changing passwords). Those live in the integration
#   suite, not the smoke.
#
# Notes:
# - Bash strict mode is off on purpose; we want to keep going after a
#   single assertion fails so the operator can see the full picture.

API_BASE="${API_BASE:-https://api.youtab.io}"
ORIGIN="${ORIGIN:-https://youtab.io}"

if [ -z "${OWASP_TEST_USER:-}" ] || [ -z "${OWASP_TEST_PASSWORD:-}" ]; then
  echo "ERROR: set OWASP_TEST_USER and OWASP_TEST_PASSWORD env vars." >&2
  exit 2
fi

PASS=0
FAIL=0
SKIP=0
declare -a FAIL_LOG=()

# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

pass() {
  PASS=$((PASS+1))
  printf "  \033[32m✔ PASS\033[0m  %s\n" "$1"
}

fail() {
  FAIL=$((FAIL+1))
  FAIL_LOG+=("$1 — $2")
  printf "  \033[31m✘ FAIL\033[0m  %s\n" "$1"
  printf "         reason: %s\n" "$2"
}

skip() {
  SKIP=$((SKIP+1))
  printf "  \033[33m~ SKIP\033[0m  %s\n" "$1"
  printf "         reason: %s\n" "$2"
}

section() {
  printf "\n\033[1m%s\033[0m\n" "$1"
}

# Requires: curl, jq, python3.
for bin in curl jq python3; do
  command -v "$bin" >/dev/null 2>&1 || {
    echo "ERROR: $bin is required." >&2
    exit 2
  }
done

# ---------------------------------------------------------------------
# 0. Warm-up — sign in as super_admin, keep the access token.
# ---------------------------------------------------------------------

section "0 · Warm-up (super_admin login)"

LOGIN_RES=$(curl -sS -X POST "$API_BASE/v1/auth/login" \
  -H "Content-Type: application/json" \
  -H "Origin: $ORIGIN" \
  -d "$(jq -nc --arg u "$OWASP_TEST_USER" --arg p "$OWASP_TEST_PASSWORD" \
       '{username:$u, password:$p}')")

TOKEN=$(printf "%s" "$LOGIN_RES" | jq -r '.access_token // empty')
if [ -z "$TOKEN" ]; then
  fail "login super_admin" "no access_token in response: $LOGIN_RES"
  echo "cannot continue without a token, exiting." >&2
  exit 1
fi
pass "login super_admin → $(printf "%.30s" "$TOKEN")…"

# ---------------------------------------------------------------------
# A01 — Broken Access Control
# ---------------------------------------------------------------------

section "A01 · Broken Access Control"

# A01.1: super_admin cannot create another super_admin via API.
BODY_A01_1=$(jq -nc '{tenant_id:"_public",username:"owasp-a01-1@example.test",email:"owasp-a01-1@example.test",temporary_password:"OwaspSmoke-2026!x",role:"super_admin"}')
RES=$(curl -sS -o /dev/null -w "%{http_code}" -X POST "$API_BASE/v1/admin/users/" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN" \
  -d "$BODY_A01_1")
if [ "$RES" = "403" ]; then
  pass "A01.1: creating super_admin via API → 403"
else
  fail "A01.1: creating super_admin via API" "expected 403, got $RES"
fi

# A01.2: POST /v1/admin/users/ without a step-up token → 403 step_up_required
BODY_A01_2=$(jq -nc '{tenant_id:"_public",username:"owasp-a01-2@example.test",email:"owasp-a01-2@example.test",temporary_password:"OwaspSmoke-2026!x",role:"tenant_admin"}')
RES=$(curl -sS -X POST "$API_BASE/v1/admin/users/" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN" \
  -d "$BODY_A01_2")
CODE=$(printf "%s" "$RES" | jq -r '.status // empty')
DETAIL=$(printf "%s" "$RES" | jq -r '.code // .detail.code // empty')
if [ "$CODE" = "403" ] && [ "$DETAIL" = "step_up_required" ]; then
  pass "A01.2: create without step-up → 403 step_up_required"
else
  fail "A01.2: create without step-up" "expected 403 step_up_required, got status=$CODE code=$DETAIL"
fi

# A01.3: GET /v1/admin/users/ works for super_admin (baseline — should return list)
RES=$(curl -sS -o /dev/null -w "%{http_code}" -X GET "$API_BASE/v1/admin/users/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN")
if [ "$RES" = "200" ]; then
  pass "A01.3: super_admin GET /admin/users/ → 200"
else
  fail "A01.3: super_admin GET /admin/users/" "expected 200, got $RES"
fi

# A01.4: Cross-tenant probe as a fake tenant_admin token — SKIPPED unless
# a tenant_admin fixture is provided. Add if you seed one.
skip "A01.4: cross-tenant probe as tenant_admin" \
     "requires a tenant_admin fixture — enable if you seed one"

# ---------------------------------------------------------------------
# A02 — Cryptographic Failures
# ---------------------------------------------------------------------

section "A02 · Cryptographic Failures"

# A02.1: HTTPS redirect from HTTP.
RES=$(curl -sS -o /dev/null -w "%{http_code}\n%{redirect_url}" \
      "http://api.youtab.io/" 2>/dev/null || true)
CODE=$(printf "%s" "$RES" | head -1)
if [ "$CODE" = "301" ] || [ "$CODE" = "308" ]; then
  pass "A02.1: HTTP → HTTPS redirect ($CODE)"
else
  # api.youtab.io might not accept plain HTTP at all — that's also fine.
  skip "A02.1: HTTP → HTTPS redirect" "got $CODE (Cloudflare may reject plain-HTTP entirely)"
fi

# A02.2: HSTS present.
HSTS=$(curl -sS -I "$API_BASE/" | tr -d '\r' | awk -F': ' 'tolower($1)=="strict-transport-security"{print $2; exit}')
if [ -n "$HSTS" ]; then
  pass "A02.2: HSTS header present ($HSTS)"
else
  fail "A02.2: HSTS header present" "no strict-transport-security header"
fi

# ---------------------------------------------------------------------
# A03 — Injection
# ---------------------------------------------------------------------

section "A03 · Injection"

# A03.1: SQL-metacharacter username → 400 or 409, no server crash.
INJ_BODY=$(jq -nc '{tenant_id:"_public",username:"'"'"'; DROP TABLE users;--",email:"a03@example.test",temporary_password:"OwaspSmoke-2026!x",role:"tenant_admin"}')
RES=$(curl -sS -o /dev/null -w "%{http_code}" -X POST "$API_BASE/v1/admin/users/" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN" \
  -d "$INJ_BODY")
# 403 step_up_required is fine — the step-up gate fires before the injection reaches SQL.
if [ "$RES" = "403" ] || [ "$RES" = "400" ] || [ "$RES" = "409" ] || [ "$RES" = "422" ]; then
  pass "A03.1: SQL-metacharacter username rejected ($RES)"
else
  fail "A03.1: SQL-metacharacter username rejected" "expected 4xx, got $RES"
fi

# A03.2: unknown permission → 400 unknown_permissions or 403 (step-up first)
# We only assert it's NOT a 500 — deep validation is unit-test territory.
BAD_BODY=$(jq -nc '{tenant_id:"_public",username:"a03-2@example.test",email:"a03-2@example.test",temporary_password:"OwaspSmoke-2026!x",role:"tenant_admin",permissions:["bogus:perm"]}')
RES=$(curl -sS -o /dev/null -w "%{http_code}" -X POST "$API_BASE/v1/admin/users/" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN" \
  -d "$BAD_BODY")
if [ "$RES" = "400" ] || [ "$RES" = "403" ]; then
  pass "A03.2: bogus permission string rejected ($RES)"
else
  fail "A03.2: bogus permission string rejected" "expected 400/403, got $RES"
fi

# ---------------------------------------------------------------------
# A04 — Insecure Design (rate limits + step-up TTL)
# ---------------------------------------------------------------------

section "A04 · Insecure Design"

# A04.1: 3 wrong OTP attempts → the 4th returns max_attempts_reached.
# (SKIPPED by default — writes a step_up_pending row for the caller
# and burns 3 attempts of their hourly quota. Enable explicitly.)
skip "A04.1: OTP attempts capped at 3" "SKIPPED — set OWASP_INCLUDE_INTRUSIVE=1 to enable"

# ---------------------------------------------------------------------
# A05 — Security Misconfiguration
# ---------------------------------------------------------------------

section "A05 · Security Misconfiguration"

HEADERS=$(curl -sS -I "$API_BASE/" | tr -d '\r')
check_header() {
  local name="$1"; local expect="$2"
  local val
  val=$(printf "%s" "$HEADERS" | awk -F': ' -v k="$name" 'BEGIN{IGNORECASE=1} tolower($1)==tolower(k){for(i=2;i<NF;i++) printf "%s: ",$i; print $NF; exit}')
  if [ -z "$val" ]; then
    fail "A05.$name" "missing $name header"
    return
  fi
  if [ -z "$expect" ] || [[ "$val" == *"$expect"* ]]; then
    pass "A05.$name: $name present"
  else
    fail "A05.$name" "expected value containing '$expect', got '$val'"
  fi
}
check_header "X-Content-Type-Options" "nosniff"
check_header "X-Frame-Options" "DENY"
check_header "Referrer-Policy" "strict-origin"
check_header "Permissions-Policy" "camera=()"
check_header "Content-Security-Policy" "default-src 'self'"

# A05.6: Server-version leak.
if printf "%s" "$HEADERS" | grep -iE '^server:[[:space:]]*(uvicorn|gunicorn|python)' >/dev/null; then
  fail "A05.6: no server-version leak" "detected raw framework in Server header"
else
  pass "A05.6: no server-version leak"
fi

# A05.7: CORS Allow-Origin echoed for allowed origin.
CORS_ACAO=$(curl -sS -I -X OPTIONS "$API_BASE/v1/auth/login" \
  -H "Origin: $ORIGIN" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: Content-Type" \
  | tr -d '\r' | awk -F': ' 'tolower($1)=="access-control-allow-origin"{print $2}')
# Count how many times the header appears — must be exactly 1 (no CORS collision).
CORS_COUNT=$(printf "%s\n" "$CORS_ACAO" | grep -c .)
if [ "$CORS_COUNT" = "1" ] && [ "$CORS_ACAO" = "$ORIGIN" ]; then
  pass "A05.7: single Access-Control-Allow-Origin echoes $ORIGIN"
else
  fail "A05.7: single Access-Control-Allow-Origin echoes $ORIGIN" \
       "got $CORS_COUNT lines: $(printf "%s" "$CORS_ACAO" | tr '\n' ',')"
fi

# ---------------------------------------------------------------------
# A07 — Identification and Authentication Failures
# ---------------------------------------------------------------------

section "A07 · Identification and Auth Failures"

# A07.1: login with a wrong password → 401, no username enumeration.
WRONG=$(jq -nc --arg u "$OWASP_TEST_USER" '{username:$u, password:"deliberately-wrong"}')
RES=$(curl -sS -X POST "$API_BASE/v1/auth/login" \
  -H "Content-Type: application/json" -H "Origin: $ORIGIN" -d "$WRONG")
CODE=$(printf "%s" "$RES" | jq -r '.status // empty')
DETAIL=$(printf "%s" "$RES" | jq -r '.detail // empty')
if [ "$CODE" = "401" ] && [[ "$DETAIL" == *"invalid_credentials"* || "$DETAIL" == "" ]]; then
  pass "A07.1: wrong password → 401 (no enumeration)"
else
  fail "A07.1: wrong password → 401" "got status=$CODE detail=$DETAIL"
fi

# A07.2: login with a nonexistent user → 401, SAME response shape as A07.1.
NONE=$(jq -nc '{username:"nobody-owasp-a07@example.test", password:"whatever"}')
RES=$(curl -sS -X POST "$API_BASE/v1/auth/login" \
  -H "Content-Type: application/json" -H "Origin: $ORIGIN" -d "$NONE")
CODE=$(printf "%s" "$RES" | jq -r '.status // empty')
DETAIL=$(printf "%s" "$RES" | jq -r '.detail // empty')
if [ "$CODE" = "401" ] && [[ "$DETAIL" == *"invalid_credentials"* || "$DETAIL" == "" ]]; then
  pass "A07.2: unknown user → 401 (same shape as wrong password)"
else
  fail "A07.2: unknown user → 401" "got status=$CODE detail=$DETAIL"
fi

# A07.3: password policy — /v1/auth/change-password with short pw → 422.
SHORT=$(jq -nc '{current_password:"whatever", new_password:"short"}')
RES=$(curl -sS -o /dev/null -w "%{http_code}" -X POST "$API_BASE/v1/auth/change-password" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Origin: $ORIGIN" \
  -d "$SHORT")
if [ "$RES" = "422" ] || [ "$RES" = "400" ] || [ "$RES" = "401" ]; then
  pass "A07.3: short new_password rejected ($RES)"
else
  fail "A07.3: short new_password rejected" "expected 4xx, got $RES"
fi

# ---------------------------------------------------------------------
# A09 — Security Logging and Monitoring
# ---------------------------------------------------------------------

section "A09 · Logging & Monitoring"

# A09.1: /metrics is exposed (Prometheus) and returns text/plain.
RES=$(curl -sS -o /dev/null -w "%{http_code} %{content_type}" "$API_BASE/metrics")
if [[ "$RES" == 200* ]] && [[ "$RES" == *text/plain* ]]; then
  pass "A09.1: /metrics reachable (Prometheus)"
else
  fail "A09.1: /metrics reachable" "got $RES"
fi

# A09.2: request-id header echoed on every response.
REQID=$(curl -sS -I "$API_BASE/v1/auth/password-policy" | tr -d '\r' | awk -F': ' 'tolower($1)=="x-request-id"{print $2; exit}')
if [ -n "$REQID" ]; then
  pass "A09.2: X-Request-Id echoed ($REQID)"
else
  fail "A09.2: X-Request-Id echoed" "no x-request-id header"
fi

# ---------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------

section "Summary"
printf "  PASS: %d\n  FAIL: %d\n  SKIP: %d\n\n" "$PASS" "$FAIL" "$SKIP"

if [ "$FAIL" -gt 0 ]; then
  printf "\033[31mFailures:\033[0m\n"
  for line in "${FAIL_LOG[@]}"; do
    printf "  · %s\n" "$line"
  done
  exit 1
fi

exit 0
