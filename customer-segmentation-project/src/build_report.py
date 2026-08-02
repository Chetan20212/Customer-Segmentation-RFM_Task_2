"""
build_report.py
-----------------
Builds reports/Customer_Segmentation_Report.pdf — a slide-style PDF
summarizing the segmentation methodology, segment profiles, and 3
targeted marketing recommendations for the high-value segments.

Run after segmentation_pipeline.py (needs outputs/segment_profiles.csv
and outputs/figures/*.png).
"""
import pandas as pd
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER

PAGE_W, PAGE_H = landscape(letter)
MARGIN = 0.6 * inch

styles = getSampleStyleSheet()
title_style = ParagraphStyle("SlideTitle", parent=styles["Title"], fontSize=26,
                              textColor=colors.HexColor("#1B2A4A"), spaceAfter=6, alignment=TA_LEFT)
kicker_style = ParagraphStyle("Kicker", parent=styles["Normal"], fontSize=11,
                               textColor=colors.HexColor("#4C72B0"), spaceAfter=14)
h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=16,
                           textColor=colors.HexColor("#1B2A4A"), spaceAfter=8)
body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11.5,
                             leading=16, spaceAfter=6)
bullet_style = ParagraphStyle("Bullet", parent=body_style, leftIndent=14, bulletIndent=0)
small_style = ParagraphStyle("Small", parent=styles["Normal"], fontSize=9,
                              textColor=colors.grey)


def slide_title_page(story):
    story.append(Spacer(1, 1.6 * inch))
    story.append(Paragraph("Customer Segmentation & Targeted Marketing Strategy", title_style))
    story.append(Paragraph("KMeans Clustering Analysis · Segment Profiles · Recommendations", kicker_style))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(
        "Dataset: Kaggle \u201cCustomer Segmentation\u201d (vetrirah/customer, Analytics Vidhya "
        "hackathon) &nbsp;|&nbsp; 8,068 customers &nbsp;|&nbsp; 4 segments identified",
        body_style))
    story.append(Spacer(1, 1.6 * inch))
    story.append(Paragraph(
        "Note: This dataset contains demographic and spending-tier attributes only "
        "(no purchase-level dates or order amounts), so segmentation uses KMeans clustering "
        "on demographic + spending-tier features as value proxies rather than literal RFM "
        "(Recency/Frequency/Monetary) metrics. See README for details.",
        small_style))
    story.append(PageBreak())


def slide_methodology(story):
    story.append(Paragraph("Methodology", title_style))
    story.append(Spacer(1, 0.15 * inch))
    bullets = [
        "<b>Data cleaning:</b> imputed missing values (mode for categoricals, median for numerics)",
        "<b>Feature engineering:</b> Age, Work_Experience, Family_Size, ordinal Spending_Score, "
        "and one-hot encoded Ever_Married / Graduated / Gender \u2014 all standardized (z-score)",
        "<b>Value proxies used in place of RFM:</b> Spending_Score \u2192 Monetary proxy; "
        "Work_Experience/Age \u2192 tenure &amp; life-stage proxy; Family_Size \u2192 household value multiplier",
        "<b>Cluster count selection:</b> evaluated k = 2\u20138 via the elbow method (inertia) and "
        "silhouette score; selected <b>k = 4</b> at the elbow knee for interpretability and to "
        "keep segments actionable for a marketing team",
        "<b>Model:</b> scikit-learn KMeans (n_init=10, random_state=42)",
    ]
    for b in bullets:
        story.append(Paragraph(f"&bull; {b}", bullet_style))
    story.append(Spacer(1, 0.25 * inch))
    img = Image("outputs/figures/01_k_selection.png", width=9.5 * inch, height=3.6 * inch)
    story.append(img)
    story.append(PageBreak())


def slide_cluster_viz(story):
    story.append(Paragraph("Segments in Feature Space", title_style))
    story.append(Spacer(1, 0.1 * inch))
    img = Image("outputs/figures/02_pca_scatter.png", width=5.6 * inch, height=4.8 * inch)
    img2 = Image("outputs/figures/04_segment_sizes.png", width=4.0 * inch, height=3.4 * inch)
    t = Table([[img, img2]], colWidths=[6.0 * inch, 4.3 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t)
    story.append(PageBreak())


def slide_profile_table(story, profile):
    story.append(Paragraph("Segment Profiles", title_style))
    story.append(Spacer(1, 0.1 * inch))

    cols = ["Persona", "Customers", "% of Base", "Avg Age", "Avg Family Size",
            "Avg Work Exp (yrs)", "Dominant Spend Tier", "% Married"]
    data = [cols]
    for _, r in profile.iterrows():
        data.append([
            r["Persona"].replace("Segment ", "S").split(":")[0] + ": " + r["Persona"].split(": ", 1)[1],
            int(r["Customers"]), f"{r['Pct_of_Base']}%", r["Avg_Age"], r["Avg_Family_Size"],
            r["Avg_Work_Experience"], r["Dominant_Spending_Tier"], f"{r['Pct_Married']}%",
        ])

    t = Table(data, colWidths=[3.3 * inch, 0.9 * inch, 0.8 * inch, 0.7 * inch,
                                 1.1 * inch, 1.1 * inch, 1.2 * inch, 0.8 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B2A4A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTSIZE", (0, 0), (-1, 0), 9.5),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF1F8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.25 * inch))
    img = Image("outputs/figures/03_segment_profiles.png", width=9.3 * inch, height=6.4 * inch)
    story.append(PageBreak())
    story.append(img)
    story.append(PageBreak())


def slide_recommendations(story, profile):
    story.append(Paragraph("Targeted Strategies for High-Value Segments", title_style))
    story.append(Spacer(1, 0.1 * inch))

    top2 = profile.head(2)
    names = [r["Persona"].split(": ", 1)[1] for _, r in top2.iterrows()]

    recs = [
        ("1. VIP Loyalty & Early-Access Program",
         f"Target: {names[0]} &amp; {names[1]} (highest Value_Score, above-average spend tier). "
         "Launch a tiered loyalty program with early access to new products/services, "
         "exclusive bundles, and priority customer support. These segments already skew "
         "toward Average/High spending \u2014 the goal is to lift retention and share-of-wallet, "
         "not just acquisition."),
        ("2. Household & Family Bundle Offers",
         "Target: segments with above-average Family_Size. Cross-sell family/household-sized "
         "bundles, multi-user subscriptions, and referral incentives ('bring a family member') "
         "\u2014 larger households have more purchase occasions and higher lifetime value potential."),
        ("3. Life-Stage-Triggered Campaigns",
         "Target: Established, married, graduate-heavy segments vs. younger/emerging segments. "
         "Use distinct messaging: premium/quality-of-life framing and financial-planning-adjacent "
         "offers for established segments; value/affordability framing and career-stage products "
         "(e.g. starter bundles) for emerging segments."),
    ]
    for h, body in recs:
        story.append(Paragraph(h, h2_style))
        story.append(Paragraph(body, body_style))
        story.append(Spacer(1, 0.12 * inch))

    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "Success metrics to track post-launch: segment-level repeat-purchase rate, "
        "average order value lift, campaign response rate, and churn rate by segment.",
        small_style))


def main():
    profile = pd.read_csv("outputs/segment_profiles.csv")

    doc = SimpleDocTemplate(
        "reports/Customer_Segmentation_Report.pdf",
        pagesize=landscape(letter),
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Customer Segmentation Report",
    )
    story = []
    slide_title_page(story)
    slide_methodology(story)
    slide_cluster_viz(story)
    slide_profile_table(story, profile)
    slide_recommendations(story, profile)
    doc.build(story)
    print("Wrote reports/Customer_Segmentation_Report.pdf")


if __name__ == "__main__":
    main()
