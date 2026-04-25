from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import yaml
import os
from loguru import logger

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def generate_pdf_report():
    config = get_config()
    report_path = os.path.join(config['reporting']['reports_path'], "final_report.pdf")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    logger.info(f"Generating PDF report at {report_path}...")
    
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 24)
    c.drawCentredString(width/2, height - 50, "Stock Market Analysis Report")
    
    c.setFont("Helvetica", 12)
    c.drawCentredString(width/2, height - 70, f"Generated on: {os.uname().nodename if hasattr(os, 'uname') else 'Local Machine'}")
    
    # Executive Summary
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 120, "1. Executive Summary")
    c.setFont("Helvetica", 10)
    summary = "This report summarizes the analysis and prediction of 5 major stocks (AAPL, MSFT, TSLA, JPM, XOM) " \
              "using historical data from 2019 to 2024. We implemented a machine learning pipeline including " \
              "feature engineering, ridge regression, random forest, and Prophet forecasting."
    c.drawString(50, height - 140, summary)
    
    # Embed Figures
    figures_path = config['reporting']['figures_path']
    fig1 = os.path.join(figures_path, "01_price_history.png")
    if os.path.exists(fig1):
        c.drawImage(fig1, 50, height - 450, width=500, height=250)
    
    c.showPage()
    
    # Page 2: Model Performance
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "2. Model Performance Summary")
    
    comparison_csv = "outputs/model_comparison.csv"
    if os.path.exists(comparison_csv):
        import pandas as pd
        df = pd.read_csv(comparison_csv)
        y_offset = height - 80
        for i, row in df.iterrows():
            c.setFont("Helvetica", 10)
            text = f"{row['Model']}: RMSE={row['RMSE']:.4f}, R2={row['R2']:.4f}"
            c.drawString(50, y_offset, text)
            y_offset -= 20
            
    c.save()
    logger.info("PDF report generation complete.")

if __name__ == "__main__":
    generate_pdf_report()
