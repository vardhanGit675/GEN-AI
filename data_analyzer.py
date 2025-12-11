import pandas as pd
import numpy as np

def detect_column_type(series: pd.Series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'
    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    if pd.api.types.is_bool_dtype(series):
        return 'boolean'
    # heuristics for geo
    unique_ratio = series.nunique() / len(series) if len(series)>0 else 0
    if series.dtype == object and unique_ratio < 0.5:
        # likely categorical
        return 'categorical'
    return 'text'

def analyze_dataframe(df: pd.DataFrame):
    summary = {}
    summary['rows'] = int(df.shape[0])
    summary['columns'] = int(df.shape[1])
    summary['columns_detail'] = {}
    for col in df.columns:
        ser = df[col]
        col_info = {
            'dtype': str(ser.dtype),
            'non_null': int(ser.count()),
            'nulls': int(ser.isnull().sum()),
            'unique': int(ser.nunique()) if ser.nunique() < 10000 else '>{}'.format(10000)
        }
        col_info['inferred_type'] = detect_column_type(ser)
        if pd.api.types.is_numeric_dtype(ser):
            col_info.update({
                'min': float(ser.min()) if not ser.dropna().empty else None,
                'max': float(ser.max()) if not ser.dropna().empty else None,
                'mean': float(ser.mean()) if not ser.dropna().empty else None,
                'std': float(ser.std()) if not ser.dropna().empty else None
            })
        summary['columns_detail'][col] = col_info
    return summary

def recommend_visuals(df: pd.DataFrame, top_n=5):
    # Very basic heuristics
    visuals = []
    cols = df.columns.tolist()
    # date + numeric -> line chart
    for c in cols:
        if pd.api.types.is_datetime64_any_dtype(df[c]) or 'date' in c.lower():
            numeric_cols = [x for x in cols if pd.api.types.is_numeric_dtype(df[x])]
            if numeric_cols:
                visuals.append({'type':'line','x':c,'y':numeric_cols[0],'reason':'date vs metric trend'})
    # categorical + numeric -> bar chart
    for c in cols:
        if df[c].dtype == object or df[c].nunique() < 50:
            numeric_cols = [x for x in cols if pd.api.types.is_numeric_dtype(df[x])]
            if numeric_cols:
                visuals.append({'type':'bar','x':c,'y':numeric_cols[0],'reason':'category comparison'})
    # geography detection naive
    geo_candidates = [c for c in cols if 'country' in c.lower() or 'city' in c.lower() or 'state' in c.lower()]
    for g in geo_candidates:
        numeric_cols = [x for x in cols if pd.api.types.is_numeric_dtype(df[x])]
        if numeric_cols:
            visuals.append({'type':'map','location':g,'value':numeric_cols[0],'reason':'geographic distribution'})
    # add KPI suggestions
    numeric_cols = [x for x in cols if pd.api.types.is_numeric_dtype(df[x])]
    if numeric_cols:
        visuals.append({'type':'kpi','value':numeric_cols[0],'reason':'key metric'})
    # dedupe and limit
    seen = set()
    out = []
    for v in visuals:
        key = tuple(sorted(v.items()))
        if key not in seen:
            out.append(v)
            seen.add(key)
        if len(out) >= top_n:
            break
    return out

