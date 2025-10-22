"""
Authentication API Endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import HTTPBearer
from datetime import datetime, timedelta
from typing import Dict, Any
import jwt

from api.schemas import UserLogin, Token, BaseResponse
from api.core.config import settings

router = APIRouter()
security = HTTPBearer()

# Mock user database (production'da real database kullanılacak)
fake_users_db = {
    "admin": {
        "id": 1,
        "username": "admin",
        "email": "admin@stockwise.ai",
        "hashed_password": "fakehashedpassword",  # production'da bcrypt kullanılacak
        "is_active": True
    },
    "demo": {
        "id": 2,
        "username": "demo",
        "email": "demo@stockwise.ai", 
        "hashed_password": "fakehashedpassword",
        "is_active": True
    }
}

def create_access_token(data: Dict[str, Any]) -> str:
    """Create JWT access token"""
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    
    encoded_jwt = jwt.encode(
        to_encode, 
        settings.SECRET_KEY, 
        algorithm=settings.ALGORITHM
    )
    return encoded_jwt

def verify_token(token: str) -> Dict[str, Any]:
    """Verify JWT token"""
    try:
        payload = jwt.decode(
            token, 
            settings.SECRET_KEY, 
            algorithms=[settings.ALGORITHM]
        )
        return payload
    except jwt.PyJWTError:
        return None

@router.post("/login", response_model=Token)
async def login(user_credentials: UserLogin):
    """
    User login endpoint
    
    Returns JWT access token for authenticated users
    """
    # Check if user exists
    user = fake_users_db.get(user_credentials.username)
    
    if not user or user["hashed_password"] != "fakehashedpassword":  # Mock password check
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password"
        )
    
    if not user["is_active"]:
        raise HTTPException(
            status_code=400,
            detail="Inactive user"
        )
    
    # Create access token
    access_token = create_access_token(
        data={"sub": user["username"], "user_id": user["id"]}
    )
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    )

@router.post("/logout")
async def logout():
    """
    User logout endpoint
    
    In a real implementation, this would invalidate the token
    """
    return BaseResponse(message="Successfully logged out")

@router.get("/me")
async def get_current_user(credentials: HTTPBearer = Depends(security)):
    """
    Get current user information
    
    Requires valid JWT token in Authorization header
    """
    token = credentials.credentials
    payload = verify_token(token)
    
    if payload is None:
        raise HTTPException(
            status_code=401,
            detail="Could not validate credentials"
        )
    
    username = payload.get("sub")
    user = fake_users_db.get(username)
    
    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )
    
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "is_active": user["is_active"]
    }

@router.get("/verify")
async def verify_token_endpoint(credentials: HTTPBearer = Depends(security)):
    """
    Verify if token is valid
    """
    token = credentials.credentials
    payload = verify_token(token)
    
    if payload is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid token"
        )
    
    return BaseResponse(message="Token is valid")

# Dependency to get current user
async def get_current_user_dependency(credentials: HTTPBearer = Depends(security)):
    """Dependency to get current authenticated user"""
    token = credentials.credentials
    payload = verify_token(token)
    
    if payload is None:
        raise HTTPException(
            status_code=401,
            detail="Could not validate credentials"
        )
    
    username = payload.get("sub")
    user = fake_users_db.get(username)
    
    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )
    
    return user 