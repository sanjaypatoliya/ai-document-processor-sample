"""
Cognito JWT verification — validates Bearer tokens against Cognito's JWKS endpoint.

PyJWKClient caches the JWKS keys in memory so each request does not make
an HTTP call to Cognito — essential for avoiding rate limits under load.
"""
import jwt
from jwt import PyJWKClient

# Module-level client — keys are cached across requests within the same Lambda/container
_jwks_client: PyJWKClient | None = None


def _get_jwks_client(cognito_region: str, user_pool_id: str) -> PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        jwks_url = (
            f"https://cognito-idp.{cognito_region}.amazonaws.com"
            f"/{user_pool_id}/.well-known/jwks.json"
        )
        _jwks_client = PyJWKClient(jwks_url, cache_keys=True)
    return _jwks_client


def verify_cognito_token(
    token: str,
    cognito_region: str,
    user_pool_id: str,
    client_id: str,
) -> dict:
    """
    Verify a Cognito JWT and return the decoded claims.

    Raises jwt.InvalidTokenError if the token is expired, tampered, or from
    the wrong user pool — FastAPI converts this to a 401 response.
    """
    jwks_client = _get_jwks_client(cognito_region, user_pool_id)
    signing_key = jwks_client.get_signing_key_from_jwt(token)

    return jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=client_id,
    )
