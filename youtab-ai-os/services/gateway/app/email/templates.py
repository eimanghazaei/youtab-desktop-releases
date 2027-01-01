def wrap_html(title: str, content: str):
    return f"""
    <html>
      <body style="font-family:Arial,sans-serif;background:#f7f7f7;padding:24px;">
        <div style="max-width:640px;margin:auto;background:white;border-radius:12px;padding:24px;">
          <h2 style="color:#111;">{title}</h2>
          <div style="color:#333;font-size:15px;line-height:1.7;">{content}</div>
          <hr style="margin-top:24px;border:none;border-top:1px solid #eee;" />
          <p style="font-size:12px;color:#777;">
            Youtab AI OS · This email was sent by direct@youtab.nl
          </p>
        </div>
      </body>
    </html>
    """

def otp_template(code: str, purpose: str):
    return wrap_html(
        "Youtab Verification Code",
        f"""
        <p>Your verification code for <b>{purpose}</b> is:</p>
        <h1 style="letter-spacing:6px;">{code}</h1>
        <p>This code expires soon. Do not share it with anyone.</p>
        """
    )

def invoice_template(invoice):
    return wrap_html(
        "Youtab Invoice",
        f"""
        <p>Your invoice has been issued.</p>
        <p><b>Invoice:</b> {invoice.id}</p>
        <p><b>Total:</b> {invoice.total / 100:.2f} {invoice.currency}</p>
        <p><b>Status:</b> {invoice.status}</p>
        """
    )
