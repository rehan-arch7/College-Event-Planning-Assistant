"""Generate valid multi-page PDF documents for the RAG knowledge base."""

from pathlib import Path
from typing import List


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_multipage_pdf(pages: List[List[str]], output_path: Path) -> None:
    """Write a standards-compliant multi-page PDF 1.4 file with Helvetica text."""
    objects: List[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica), 4: Bold Font (Helvetica-Bold)
    num_pages = len(pages)
    first_page_obj = 5

    page_refs = " ".join(f"{first_page_obj + i * 2} 0 R" for i in range(num_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{page_refs}] /Count {num_pages} >>".encode("latin-1"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    for i, lines in enumerate(pages):
        page_obj_num = first_page_obj + i * 2
        content_obj_num = page_obj_num + 1

        stream_cmds = ["BT", "/F2 14 Tf", "50 755 Td", "18 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
                stream_cmds.append("/F1 10.5 Tf")
                stream_cmds.append("15 TL")
                stream_cmds.append("T*")
            elif line.startswith("Section "):
                stream_cmds.append("/F2 11.5 Tf")
                stream_cmds.append(f"({escaped}) Tj")
                stream_cmds.append("/F1 10.5 Tf")
                stream_cmds.append("T*")
            else:
                stream_cmds.append(f"({escaped}) Tj")
                stream_cmds.append("T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_obj_num} 0 R >>"
        ).encode("latin-1")
        content_dict = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    pdf_parts = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
    offsets = [0]
    for obj_id, obj_body in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(f"{obj_id} 0 obj\n".encode("latin-1") + obj_body + b"\nendobj\n")

    xref_offset = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("latin-1"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"".join(pdf_parts + xref_lines + [trailer]))


def main() -> None:
    samples_dir = Path(__file__).resolve().parents[1] / "samples"

    event_guidelines_pages = [
        [
            "College Event Planning Guidelines (Page 1 of 3)",
            "Section 1: Approval, Lead-Time, and Budget Policy",
            "1.1 Faculty Advisor Approval: All student and departmental college events require",
            "written or digital approval from a designated faculty advisor prior to booking.",
            "1.2 Advance Notice Period: Standard campus events require at least 14 days advance",
            "notice prior to the event date. Events with more than 100 attendees or external",
            "guest speakers require a minimum of 21 days advance notice.",
            "1.3 Standard Budget Ceiling: Standard student event proposals have a budget cap",
            "of USD 5000. Any proposal exceeding USD 5000 must either reduce scope using approved",
            "cost catalogue alternatives or be escalated to the Faculty Chair for special review.",
            "1.4 Catalogue Grounding: Every requested item, service, and venue fee must reference",
            "an approved item in cost_catalogue.csv. Unlisted items lack verified pricing.",
        ],
        [
            "College Event Planning Guidelines (Page 2 of 3)",
            "Section 2: Scheduling, Catering, and Safety Standards",
            "2.1 Mandatory Schedule: Proposals must specify exact start time, end time, setup",
            "buffer (minimum 30 minutes), and teardown buffer (minimum 30 minutes).",
            "2.2 Evening Curfew & Security: Events ending after 22:00 (10:00 PM) require campus",
            "security staffing at a ratio of 1 SecurityGuard per 100 attendees.",
            "2.3 Catering Rules: Events serving food to more than 50 attendees must select",
            "either CateringStandard (USD 18/person) or CateringFullMeal (USD 32/person) from",
            "the approved cost catalogue, including vegetarian and allergen-labeled options.",
            "2.4 Fire & Pyrotechnic Ban: Open flames, candles, smoke machines, drones indoors,",
            "and pyrotechnics are strictly prohibited across all campus indoor spaces.",
        ],
        [
            "College Event Planning Guidelines (Page 3 of 3)",
            "Section 3: Accessibility, Inclusivity, and Escalation Rules",
            "3.1 Accessibility Compliance: Every proposal must include step-free entrance",
            "verification, reserved wheelchair seating (at least 4 spaces per 100 seats), and",
            "accessible restroom access.",
            "3.2 Audio & Visual Accessibility: Events with 40 or more attendees must provide at",
            "least one wireless Microphone and SoundSystem or live captions for speakers.",
            "3.3 Conflict Resolution: When a draft proposal violates budget or venue limits,",
            "the Event Planner should collaborate with reviewers to substitute compliant venues",
            "or lower-cost catering before requesting human sign-off.",
            "Section 4: Missing Evidence & Unresolved Conflict Escalation",
            "4.1 Escalation Trigger: If required pricing evidence is missing from the cost",
            "catalogue or a venue/policy conflict cannot be resolved automatically, escalate",
            "immediately to the Faculty Approver with explicit citations and conflict notes.",
        ],
    ]

    venue_rules_pages = [
        [
            "Campus Venue Rules & Room Directory (Page 1 of 3)",
            "Section 1: Approved Venues and Maximum Capacities",
            "1.1 Seminar Room B-204: Maximum capacity 60 people. Rental fee USD 150.",
            "Includes built-in whiteboard; portable Projector optional. Quiet zone after 20:00.",
            "1.2 Student Union Atrium: Maximum capacity 120 people. Rental fee USD 350.",
            "Flexible layout supporting up to 120 Chairs and 15 Tables. Accessibility ramps at",
            "North and South doors. Electric-only equipment permitted.",
            "1.3 Engineering Auditorium (Hall A): Maximum capacity 200 people. Rental fee USD 600.",
            "Fixed tiered seating plus stage, ramp access at North and East entrances.",
            "Requires an AVTechnician (USD 180) whenever SoundSystem or Projector is used.",
            "1.4 Main Quad (Outdoor Lawn): Maximum capacity 350 people. Rental fee USD 400.",
            "Requires indoor rain backup reservation and zero amplified audio after 21:00.",
        ],
        [
            "Campus Venue Rules & Room Directory (Page 2 of 3)",
            "Section 2: Equipment, Noise, and Fire Safety Regulations",
            "2.1 Noise Limit: Indoor amplified audio must not exceed 70 dB after 22:00 (10:00 PM).",
            "Outdoor events on Main Quad must cease amplified sound by 21:00 (9:00 PM).",
            "2.2 Electrical & Flame Policy: Only UL-listed electrical equipment is allowed.",
            "No open flames, gas burners, candles, fireworks, or fog machines are permitted.",
            "2.3 Egress & Seating Clearance: Maintain 1.2m clear aisles at all times. For",
            "events using portable furniture, order Chairs and Tables matching attendee count",
            "(1 Chair per attendee in Atrium/Quad; Hall A has built-in seating).",
            "2.4 Accessibility Ramp Rule: If a room entrance lacks permanent ramps or hosts",
            "stage access, an AccessibilityRampKit (USD 120) must be included.",
        ],
        [
            "Campus Venue Rules & Room Directory (Page 3 of 3)",
            "Section 3: Parking, Security, and Post-Event Restoration",
            "3.1 Staff & Guest Parking: Parking permits are mandatory for external guest and",
            "staff vehicles. Include ParkingPermitPack (10 permits per pack, USD 80) if external",
            "speakers or off-campus guests are attending.",
            "3.2 Evening Security Staffing: Any event extending past 22:00 (10:00 PM) or hosting",
            "more than 150 attendees in the evening must include SecurityGuard staffing.",
            "3.3 Cleanup & Turnover: Organizers must restore the venue within 60 minutes of",
            "the scheduled end time. Damage or late vacate incurs departmental penalties.",
        ],
    ]

    build_multipage_pdf(event_guidelines_pages, samples_dir / "event_guidelines.pdf")
    build_multipage_pdf(venue_rules_pages, samples_dir / "venue_rules.pdf")
    print("Generated valid multi-page PDFs in", samples_dir)


if __name__ == "__main__":
    main()
