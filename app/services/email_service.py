"""
Email automation service.
Renders email templates using Jinja2 and simulates sending by logging
the full payload. SMTP integration is a single function swap away.
"""

import os
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.models.schemas import DecisionType, EmailPayload, ParsedResume
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Template engine setup ─────────────────────────────────────────────────────
TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "..", "prompts", "email_templates")

_jinja_env: Optional[Environment] = None


def _get_jinja_env() -> Environment:
    global _jinja_env
    if _jinja_env is None:
        _jinja_env = Environment(
            loader=FileSystemLoader(TEMPLATE_DIR),
            autoescape=select_autoescape(["html", "txt"]),
        )
    return _jinja_env


# ── Template-to-decision mapping ───────────────────────────────────────────────
DECISION_TEMPLATE_MAP: dict[DecisionType, tuple[str, str]] = {
    DecisionType.REJECT: ("rejection.html", "Thank you for applying — Application Update"),
    DecisionType.SCREENING: ("screening.html", "Next Step: Screening Call Invitation"),
    DecisionType.INTERVIEW: ("interview.html", "Congratulations! Technical Interview Invitation"),
}

SENDER_EMAIL = os.getenv("SENDER_EMAIL", "hiring@company.com")
COMPANY_NAME = os.getenv("COMPANY_NAME", "AcmeCorp Engineering")


async def build_and_simulate_email(
    parsed_resume: ParsedResume,
    decision: DecisionType,
    score: float,
    summary: str = "",
) -> EmailPayload:
    """
    Render an email template and simulate delivery by logging the payload.

    Args:
        parsed_resume: Candidate data (name, email).
        decision:      Routing decision (reject / screening / interview).
        score:         Final numeric score.
        summary:       AI-generated candidate summary (optional).

    Returns:
        EmailPayload with to, subject, body, and template_name.
    """
    template_name, subject = DECISION_TEMPLATE_MAP[decision]

    context = {
        "candidate_name": parsed_resume.candidate_name,
        "score": score,
        "summary": summary,
        "company_name": COMPANY_NAME,
        "sender_email": SENDER_EMAIL,
    }

    try:
        env = _get_jinja_env()
        template = env.get_template(template_name)
        body = template.render(**context)
    except Exception as exc:
        logger.warning(f"Template render failed ({exc}), using plain-text fallback")
        body = _plain_text_fallback(decision, parsed_resume.candidate_name, COMPANY_NAME)

    recipient = parsed_resume.email or "candidate@unknown.com"

    payload = EmailPayload(
        to=recipient,
        subject=subject,
        body=body,
        template_name=template_name,
    )

    _simulate_send(payload)
    return payload


def _simulate_send(payload: EmailPayload) -> None:
    """
    Simulate sending an email.
    In production: swap this for an SMTP / SendGrid / SES call.
    """
    logger.info(
        "📧 [SIMULATED EMAIL SEND]",
        extra={
            "to": payload.to,
            "subject": payload.subject,
            "template": payload.template_name,
            "body_preview": payload.body[:200],
        },
    )
    # ── Future SMTP integration point ──────────────────────────────────────
    # import smtplib
    # from email.mime.text import MIMEText
    # msg = MIMEText(payload.body, "html")
    # msg["Subject"] = payload.subject
    # msg["From"] = SENDER_EMAIL
    # msg["To"] = payload.to
    # with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
    #     server.login(SMTP_USER, SMTP_PASS)
    #     server.send_message(msg)
    # ── End SMTP block ──────────────────────────────────────────────────────


def _plain_text_fallback(
    decision: DecisionType,
    candidate_name: str,
    company: str,
) -> str:
    messages = {
        DecisionType.REJECT: (
            f"Dear {candidate_name},\n\n"
            f"Thank you for your interest in {company}. After careful review, "
            f"we will not be moving forward with your application at this time. "
            f"We wish you all the best in your job search.\n\n"
            f"Best regards,\n{company} Recruiting Team"
        ),
        DecisionType.SCREENING: (
            f"Dear {candidate_name},\n\n"
            f"We're pleased to invite you to a screening call with the {company} team. "
            f"Please reply to this email to schedule a 30-minute call at your convenience.\n\n"
            f"Best regards,\n{company} Recruiting Team"
        ),
        DecisionType.INTERVIEW: (
            f"Dear {candidate_name},\n\n"
            f"Congratulations! We'd like to invite you to a technical interview with {company}. "
            f"Our team was impressed by your profile and we'd love to learn more about your experience.\n\n"
            f"Best regards,\n{company} Engineering Team"
        ),
    }
    return messages[decision]
