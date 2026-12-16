from __future__ import annotations

# Starter liquid universe for the Yahoo fallback (ZOMATO is now ETERNAL; Tata
# Motors passenger vehicles trades as TMPV after the 2025 demerger). The provider interface is designed for an NSE/BSE master
# file to be dropped in later; this avoids relying on fragile exchange scraping.
NSE_LIQUID = [
    "RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","INFY.NS","TCS.NS",
    "BHARTIARTL.NS","ITC.NS","LT.NS","AXISBANK.NS","KOTAKBANK.NS","M&M.NS",
    "TMPV.NS","MARUTI.NS","SUNPHARMA.NS","NTPC.NS","POWERGRID.NS",
    "TATASTEEL.NS","ADANIENT.NS","ADANIPORTS.NS","HINDALCO.NS","JSWSTEEL.NS",
    "BAJFINANCE.NS","BAJAJFINSV.NS","HCLTECH.NS","WIPRO.NS","TECHM.NS",
    "TITAN.NS","ASIANPAINT.NS","ULTRACEMCO.NS","ONGC.NS","COALINDIA.NS",
    "EICHERMOT.NS","HEROMOTOCO.NS","BAJAJ-AUTO.NS","TATACONSUM.NS","NESTLEIND.NS",
    "HINDUNILVR.NS","CIPLA.NS","DRREDDY.NS","DIVISLAB.NS","APOLLOHOSP.NS",
    "INDUSINDBK.NS","FEDERALBNK.NS","IDFCFIRSTB.NS","DLF.NS","BEL.NS","HAL.NS",
    "TRENT.NS","ETERNAL.NS","JIOFIN.NS","IREDA.NS","INDIGO.NS","IOC.NS"
]

GLOBAL = {"^NSEI":"NIFTY 50","^NSEBANK":"NIFTY BANK","^INDIAVIX":"INDIA VIX",
          "^GSPC":"S&P 500","^IXIC":"NASDAQ","^DJI":"DOW JONES","^N225":"NIKKEI",
          "^HSI":"HANG SENG","GC=F":"GOLD","CL=F":"CRUDE OIL","INR=X":"USD/INR"}
