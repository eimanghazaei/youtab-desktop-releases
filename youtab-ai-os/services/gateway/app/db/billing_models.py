from app.db.database import Base
from sqlalchemy import Boolean, Column, DateTime, Integer, String


class Invoice(Base):

    __tablename__ = "invoices"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    product_id = Column(String, nullable=False, index=True)
    plan_id = Column(String, nullable=False)

    status = Column(String, default="draft")
    currency = Column(String, default="EUR")
    subtotal = Column(Integer)
    tax = Column(Integer)
    total = Column(Integer)

    issued_at = Column(DateTime, nullable=True)
    due_at = Column(DateTime, nullable=True)
    paid_at = Column(DateTime, nullable=True)

    active = Column(Boolean, default=True)


class InvoiceItem(Base):

    __tablename__ = "invoice_items"

    id = Column(String, primary_key=True, index=True)
    invoice_id = Column(String, nullable=False, index=True)
    description = Column(String, nullable=False)
    quantity = Column(Integer, default=1)
    unit_price = Column(Integer)
    total = Column(Integer)
