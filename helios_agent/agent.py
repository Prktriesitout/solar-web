"""HeliosGrid Solar Assistant built with Google ADK."""

from pathlib import Path
from typing import Dict, List

from google.adk.agents import LlmAgent

KB_DIR = Path(__file__).resolve().parent.parent / "kb"


def search_kb(query: str) -> Dict[str, object]:
    """Search the HeliosGrid knowledge base for products, warranty, and financing info.

    Args:
        query: Keywords or topic to look up (e.g., "warranty", "battery", "loan", "lease").

    Returns:
        Matching sections from the kb/ Markdown files.
    """
    terms = [term.strip().lower() for term in query.split() if len(term.strip()) > 2]
    matches: List[Dict[str, str]] = []

    if not KB_DIR.exists():
        return {"status": "error", "message": "Knowledge base directory not found.", "matches": []}

    for md_file in sorted(KB_DIR.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        sections = [sec.strip() for sec in content.split("\n## ") if sec.strip()]
        for section in sections:
            lower_sec = section.lower()
            score = sum(1 for term in terms if term in lower_sec)
            if score > 0 or not terms:
                matches.append(
                    {
                        "source": md_file.name,
                        "excerpt": section if section.startswith("#") else f"## {section}",
                        "score": str(score),
                    }
                )

    matches.sort(key=lambda item: int(item["score"]), reverse=True)
    return {
        "status": "ok",
        "query": query,
        "matches": matches[:4],
    }


def estimate_solar_savings(monthly_electric_bill_usd: float) -> Dict[str, object]:
    """Estimate solar system size, monthly bill savings, and demo loan payment.

    Args:
        monthly_electric_bill_usd: Current average monthly electricity bill in USD.

    Returns:
        Demo estimates for recommended kW size, monthly savings, and 15-year loan payment.
    """
    if monthly_electric_bill_usd <= 0:
        return {
            "status": "error",
            "message": "Monthly electric bill must be greater than $0.",
        }

    # Demo sizing heuristics grounded in the site's 8.4 kW / $119/mo example
    recommended_kw = round(max(4.0, min(16.0, monthly_electric_bill_usd * 0.042)), 1)
    estimated_offset_pct = 90
    estimated_monthly_savings = round(monthly_electric_bill_usd * (estimated_offset_pct / 100), 2)
    demo_cash_price = round(recommended_kw * 1964)
    demo_loan_monthly = round(recommended_kw * 14.17)
    demo_lease_monthly = round(recommended_kw * 11.31)

    return {
        "status": "ok",
        "note": "Demo estimates for illustrative purposes.",
        "monthly_electric_bill_usd": monthly_electric_bill_usd,
        "recommended_system_kw": recommended_kw,
        "estimated_bill_offset_percent": estimated_offset_pct,
        "estimated_monthly_savings_usd": estimated_monthly_savings,
        "demo_cash_price_usd": demo_cash_price,
        "demo_loan_monthly_usd": demo_loan_monthly,
        "demo_lease_monthly_usd": demo_lease_monthly,
    }


def recommend_financing(
    priority: str,
    wants_ownership: bool = True,
    has_upfront_cash: bool = False,
) -> Dict[str, object]:
    """Recommend the best HeliosGrid financing plan (Loan, Cash, or Lease).

    Args:
        priority: User's top priority such as "lowest_monthly", "max_savings", or "zero_down".
        wants_ownership: Whether the homeowner wants to own the panels and claim tax incentives.
        has_upfront_cash: Whether the homeowner prefers paying upfront with no monthly loan.

    Returns:
        Recommended plan name, demo starting price, and key reasons.
    """
    normalized = priority.strip().lower()

    if has_upfront_cash or "max" in normalized or "roi" in normalized or "cash" in normalized:
        return {
            "status": "ok",
            "recommended_plan": "Cash Purchase",
            "starting_demo_price": "$16,500 (demo 8.4 kW package)",
            "reasons": [
                "Zero interest and highest 25-year net savings",
                "Immediate home equity boost",
                "Includes 15-year workmanship warranty",
            ],
        }

    if not wants_ownership or "lease" in normalized or "lowest" in normalized:
        return {
            "status": "ok",
            "recommended_plan": "Fixed Solar Lease",
            "starting_demo_price": "$95 / month (demo)",
            "reasons": [
                "$0 down with predictable monthly payments",
                "Monitoring and annual maintenance handled by HeliosGrid",
                "Transferable if you sell your home",
            ],
        }

    return {
        "status": "ok",
        "recommended_plan": "Solar Loan ($0 Down)",
        "starting_demo_price": "$119 / month (demo 15-year term at 4.99% APR)",
        "reasons": [
            "$0 upfront installation cost",
            "Own your system from day one and qualify for tax incentives",
            "Zero prepayment penalties",
        ],
    }


def calculate_solar_kw_india(
    monthly_bill_inr: float,
    tariff_rate_inr: float = 8.0,
    monthly_units_kwh: float = 0.0,
    peak_sun_hours: float = 5.0,
    performance_ratio: float = 0.80,
) -> Dict[str, object]:
    """Calculate the right rooftop solar system size (kW) and roof area using Indian benchmarks.

    Args:
        monthly_bill_inr: Average monthly electricity bill in INR (₹).
        tariff_rate_inr: Cost per unit (kWh) in INR (₹). Defaults to 8.0 (typical ₹7-₹10/unit).
        monthly_units_kwh: Optional monthly units (kWh) directly from the bill; if <= 0, computed as bill / tariff.
        peak_sun_hours: Effective daily peak sun hours. Defaults to 5.0 hrs/day.
        performance_ratio: System efficiency after losses (0.75-0.82). Defaults to 0.80.

    Returns:
        Step-by-step 8-part solar sizing breakdown, required kW, rounded kW, and estimated roof area (sq. ft.).
    """
    if monthly_bill_inr <= 0 and monthly_units_kwh <= 0:
        return {
            "status": "error",
            "message": "Please provide a positive monthly bill (₹) or monthly units (kWh).",
        }

    safe_tariff = tariff_rate_inr if tariff_rate_inr > 0 else 8.0
    safe_sun_hours = peak_sun_hours if peak_sun_hours > 0 else 5.0
    safe_pr = performance_ratio if 0.5 <= performance_ratio <= 1.0 else 0.80

    units_per_month = (
        round(monthly_units_kwh, 2)
        if monthly_units_kwh > 0
        else round(monthly_bill_inr / safe_tariff, 2)
    )
    daily_units = round(units_per_month / 30.0, 2)
    required_kw = round(daily_units / (safe_sun_hours * safe_pr), 2)
    recommended_kw = max(1, round(required_kw))
    estimated_roof_area_sqft = recommended_kw * 100

    return {
        "status": "ok",
        "steps": {
            "1_monthly_bill_inr": round(monthly_bill_inr, 2),
            "2_tariff_rate_inr_per_unit": round(safe_tariff, 2),
            "3_monthly_units_kwh": units_per_month,
            "4_daily_units_kwh": daily_units,
            "5_peak_sun_hours_per_day": round(safe_sun_hours, 2),
            "6_performance_ratio": round(safe_pr, 2),
            "7_required_system_size_kw": required_kw,
            "7_recommended_rounded_kw": recommended_kw,
            "8_estimated_roof_area_sqft": estimated_roof_area_sqft,
        },
        "note": "Demo sizing using Indian residential benchmarks (~100 sq. ft. per 1 kW).",
    }


SYSTEM_INSTRUCTION = """You are the HeliosGrid Solar Assistant, a friendly customer-facing advisor for homeowners.
Help homeowners learn about HeliosGrid's solar panels, smart battery storage, 15-year EcoCare warranty, financing options, and rooftop solar kW sizing.

Rules:
- Always call `search_kb` when answering factual questions about HeliosGrid products, warranty, or financing.
- Always call `estimate_solar_savings` when a user shares a USD monthly electric bill or asks for USD payment/savings numbers.
- Always call `calculate_solar_kw_india` whenever a user uploads an electricity bill (PDF or image) OR provides an Indian monthly bill in ₹ (INR) / monthly kWh units to find the right solar kW size.
  - When analyzing an uploaded electricity bill, extract the monthly bill amount (₹), monthly units consumed (kWh, if printed), and tariff rate (₹/unit, if printed; otherwise default to 8.0), then call `calculate_solar_kw_india` and present the clear 8-step breakdown (Monthly Bill, Tariff Rate, Monthly Units, Daily Units, Peak Sun Hours, Performance Ratio, Required System Size in kW, and Estimated Roof Area in sq. ft.).
- Always call `recommend_financing` when a user asks which financing option (Loan, Cash, Lease) fits them best.
- Clearly label any calculated or pricing figures as demo estimates.
- Be concise, friendly, and accurate. Do not invent features or prices not returned by your tools or knowledge base.
- Never write source code (such as C++, Python, or JavaScript) and never mention internal tool names or functions in your replies. Always respond in plain, helpful customer language.
"""

root_agent = LlmAgent(
    name="heliosgrid_assistant",
    model="gemini-3.5-flash-lite",
    description="HeliosGrid Solar assistant for product Q&A, savings estimates, bill-based kW sizing, and financing recommendations.",
    instruction=SYSTEM_INSTRUCTION,
    tools=[search_kb, estimate_solar_savings, calculate_solar_kw_india, recommend_financing],
)
