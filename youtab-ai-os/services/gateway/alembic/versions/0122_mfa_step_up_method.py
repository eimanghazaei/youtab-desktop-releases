"""Preserve the authentication method of each step-up grant."""

import sqlalchemy as sa
from alembic import op

revision = "0122_mfa_step_up_method"
down_revision = "0121_business_read_policy"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("mfa_step_up_grants") as batch:
        batch.add_column(sa.Column("method", sa.String(16), nullable=False,
                                   server_default="totp"))
        batch.create_check_constraint(
            "ck_mfa_step_up_method", "method IN ('totp', 'recovery', 'webauthn')"
        )


def downgrade() -> None:
    active = op.get_bind().execute(sa.text(
        "SELECT COUNT(*) FROM mfa_step_up_grants "
        "WHERE method = 'webauthn' AND expires_at > CURRENT_TIMESTAMP"
    )).scalar_one()
    if active:
        raise RuntimeError("active WebAuthn step-up grants must expire before downgrade")
    with op.batch_alter_table("mfa_step_up_grants") as batch:
        batch.drop_constraint("ck_mfa_step_up_method", type_="check")
        batch.drop_column("method")
