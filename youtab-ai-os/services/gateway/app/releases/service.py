from uuid import uuid4
from datetime import datetime

from app.db.database import SessionLocal
from app.db.release_models import ReleaseRecord

def create_release(req):
    db = SessionLocal()

    release = ReleaseRecord(
        id=str(uuid4()),
        product_id=req.product_id,
        platform=req.platform,
        version=req.version,
        channel=req.channel,
        file_url=req.file_url,
        checksum=req.checksum,
        size_mb=req.size_mb,
        active=True,
        created_at=datetime.utcnow()
    )

    db.add(release)
    db.commit()

    result = {
        "release_id": release.id,
        "platform": release.platform,
        "version": release.version,
        "channel": release.channel,
        "active": release.active
    }

    db.close()
    return result

def list_releases():
    db = SessionLocal()

    items = db.query(ReleaseRecord).order_by(
        ReleaseRecord.created_at.desc()
    ).all()

    result = [
        {
            "id": x.id,
            "product_id": x.product_id,
            "platform": x.platform,
            "version": x.version,
            "channel": x.channel,
            "file_url": x.file_url,
            "checksum": x.checksum,
            "size_mb": x.size_mb,
            "active": x.active,
            "created_at": x.created_at.isoformat() if x.created_at else None
        }
        for x in items
    ]

    db.close()
    return result
