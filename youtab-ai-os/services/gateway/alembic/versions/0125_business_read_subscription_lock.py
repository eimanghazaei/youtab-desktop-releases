"""Serialize paid-subscription changes with verified business-read closure."""

from alembic import op

revision = "0125_business_read_sub_lock"
down_revision = "0124_provider_credentials"
branch_labels = None
depends_on = None

LOCK_NAMESPACE = 7993462

FUNCTION_SQL = f"""
CREATE FUNCTION simorgh_business_read_subscription_lock() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE first_org text;
DECLARE second_org text;
BEGIN
    IF TG_OP = 'INSERT' THEN
        PERFORM pg_advisory_xact_lock({LOCK_NAMESPACE}, hashtext(NEW.org_id));
        RETURN NEW;
    ELSIF TG_OP = 'DELETE' THEN
        PERFORM pg_advisory_xact_lock({LOCK_NAMESPACE}, hashtext(OLD.org_id));
        RETURN OLD;
    END IF;
    first_org := LEAST(OLD.org_id, NEW.org_id);
    second_org := GREATEST(OLD.org_id, NEW.org_id);
    PERFORM pg_advisory_xact_lock({LOCK_NAMESPACE}, hashtext(first_org));
    IF first_org <> second_org THEN
        PERFORM pg_advisory_xact_lock({LOCK_NAMESPACE}, hashtext(second_org));
    END IF;
    RETURN NEW;
END;
$$
"""

TRIGGER_SQL = """
CREATE TRIGGER trg_simorgh_business_read_subscription_lock
BEFORE INSERT OR UPDATE OR DELETE ON subscriptions
FOR EACH ROW EXECUTE FUNCTION simorgh_business_read_subscription_lock()
"""


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(FUNCTION_SQL)
    op.execute(TRIGGER_SQL)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("DROP TRIGGER trg_simorgh_business_read_subscription_lock ON subscriptions")
    op.execute("DROP FUNCTION simorgh_business_read_subscription_lock()")
