from fastapi import HTTPException

def parse_scopes(scopes: str):
    if not scopes:
        return []

    return [
        scope.strip()
        for scope in scopes.split(",")
        if scope.strip()
    ]

def require_scope(api_key, required_scope: str):

    scopes = parse_scopes(
        getattr(api_key, "scopes", "")
    )

    if required_scope not in scopes:
        raise HTTPException(
            status_code=403,
            detail="missing_required_scope"
        )

    return True
