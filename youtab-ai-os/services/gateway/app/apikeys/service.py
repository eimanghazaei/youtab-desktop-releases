from uuid import uuid4

from sqlalchemy.orm import Session

from app.db.database import SessionLocal

from app.db.apikey_models import APIKey

from app.apikeys.security import (
    generate_api_key,
    hash_api_key
)

def create_api_key(name: str):

    db: Session = SessionLocal()

    raw_key = generate_api_key()

    key_id = str(uuid4())

    db_key = APIKey(
        id=key_id,
        name=name,
        hashed_key=hash_api_key(raw_key),
        active=True
    )

    db.add(db_key)

    db.commit()

    db.close()

    return {
        "api_key": raw_key,
        "key_id": key_id
    }

def verify_api_key(api_key: str):

    db: Session = SessionLocal()

    hashed = hash_api_key(api_key)

    key = (
        db.query(APIKey)
        .filter(
            APIKey.hashed_key == hashed,
            APIKey.active == True
        )
        .first()
    )

    db.close()

    return key
