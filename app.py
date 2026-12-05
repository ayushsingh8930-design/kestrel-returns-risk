
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional
from catboost import CatBoostClassifier
import pandas as pd, numpy as np, os

app = FastAPI(title="Kestrel Returns Risk", version="1.0")
MODEL_PATH=os.path.join(os.path.dirname(__file__),"model.cbm")
model=CatBoostClassifier()
model.load_model(MODEL_PATH)

class Order(BaseModel):
    order_id: Optional[str]=None
    order_placed_at: str
    customer_id: Optional[str]=None
    sku: Optional[str]=None
    sales_channel: str="web"
    payment_mode: str="prepaid_upi"
    discount_pct: float=0
    qty: int=1
    order_value_inr: float=1000
    promised_delivery_days: int=5
    delivery_pincode: str="000000"
    is_gift: str="N"
    customer_prior_orders: int=0
    customer_prior_returns: int=0
    delivery_note: str=""
    customer_city: str="Unknown"
    customer_state: str="Unknown"
    shield_member: str="Unknown"
    product_family: str="Unknown"
    product_model_name: str="Unknown"
    list_price_inr: float=0
    warranty_months: int=0
    launch_date: Optional[str]=None

def features(d):
    x=pd.DataFrame([d])
    x["order_placed_at"]=pd.to_datetime(x["order_placed_at"],errors="coerce")
    x["order_month"]=x.order_placed_at.dt.month
    x["order_dayofweek"]=x.order_placed_at.dt.dayofweek
    x["order_hour"]=x.order_placed_at.dt.hour
    x["order_day"]=x.order_placed_at.dt.day
    x["is_weekend"]=(x.order_dayofweek>=5).astype(int)
    x["prior_return_rate"]=x.customer_prior_returns/(x.customer_prior_orders.replace(0,np.nan))
    x["prior_return_rate"]=x.prior_return_rate.fillna(0)
    x["no_prior_orders"]=(x.customer_prior_orders==0).astype(int)
    x["no_address"]=(x.delivery_pincode.fillna("000000").astype(str).str.zfill(6)=="000000").astype(int)
    x["note_length"]=x.delivery_note.fillna("").astype(str).str.len()
    note=x.delivery_note.fillna("").astype(str).str.lower()
    for word in ["call","security","office","gift","demo","urgent","address","gate","leave","weekday","install"]:
        x["note_"+word]=note.str.contains(word,regex=False).astype(int)
    x["customer_tenure_days"]=-1
    x["product_age_days"]=-1
    x["price_ratio"]=x.order_value_inr/(x.list_price_inr.replace(0,np.nan)*x.qty.replace(0,np.nan))
    x["price_ratio"]=x.price_ratio.replace([np.inf,-np.inf],np.nan)
    x=x.rename(columns={"customer_city":"city","customer_state":"state","product_family":"family","product_model_name":"model_name"})
    drop=["order_id","order_placed_at","customer_id","sku","delivery_note","launch_date","last_service_event_type","pickup_scheduled_at","source","returned"]
    x=x.drop(columns=[c for c in drop if c in x.columns],errors="ignore")
    cats=["sales_channel","payment_mode","is_gift","city","state","shield_member","family","model_name"]
    for c in cats:
        if c not in x: x[c]="Unknown"
        x[c]=x[c].fillna("Unknown").astype(str)
    # model trained on the same field order
    wanted=model.feature_names_
    for c in wanted:
        if c not in x: x[c]="Unknown" if c in cats else -1
    x=x[wanted]
    for c in x.columns:
        if c not in cats: x[c]=pd.to_numeric(x[c],errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(-1)
    return x

@app.get("/health")
def health(): return {"status":"ok","model":"CatBoost returns-risk v1"}
@app.post("/predict")
def predict(order: Order):
    d=order.model_dump()
    p=float(model.predict_proba(features(d))[0,1])
    reasons=[]
    if d["payment_mode"]=="cod": reasons.append("Cash-on-delivery orders showed higher historical return risk.")
    if d["customer_prior_orders"]>0 and d["customer_prior_returns"]/d["customer_prior_orders"]>=0.25:
        reasons.append("Customer has a comparatively high prior-return rate.")
    if d["discount_pct"]>=20: reasons.append("A high checkout discount is associated with elevated return risk.")
    if d["promised_delivery_days"]>=7: reasons.append("Longer promised delivery windows were a risk signal.")
    if d["delivery_pincode"]=="000000": reasons.append("No delivery address was captured; confirm details before dispatch.")
    if d["shield_member"]=="Y": reasons.append("Shield member: protect the high-lifetime-value relationship; prefer a confirmation call.")
    if not reasons: reasons=["No single dominant rule fired; score reflects the combined historical pattern."]
    return {"order_id":d.get("order_id"),"return_probability":round(p,4),
            "risk_band":"high" if p>=0.30 else ("medium" if p>=0.12 else "low"),
            "recommended_action":"confirmation_call_review" if p>=0.1118 else "standard_dispatch",
            "reasons":reasons,"note":"Risk score is not a dispatch hold instruction. Validate with a controlled pilot."}

app.mount("/",StaticFiles(directory=os.path.join(os.path.dirname(__file__),"static"),html=True),name="static")
