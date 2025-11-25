import pandas as pd
import numpy as np
import re
import tempfile
import os
import time


# =========================================================================
# SECTION 1: NORMALIZATION & TEXT UTILITIES
# =========================================================================

def _norm_text(s):
    """Normalize text: lowercase, strip, collapse whitespace."""
    if pd.isna(s):
        return ""
    t = str(s).strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t


def _norm_product_key(s):
    """
    Normalize Product to canonical 'retailer|name' lowercased form.
    Examples:
      'wkkc ahold|All Bran Cereal M' -> 'ahold|all bran cereal m'
      'ahold|All Bran Cereal M' -> 'ahold|all bran cereal m'
    """
    if pd.isna(s):
        return ""
    s0 = str(s).strip()
    m = re.search(r"(\S+\|.*)$", s0)
    key = m.group(1) if m else s0
    return _norm_text(key)


def split_product(product_str):
    """
    Split product string like 'ahold|cocoa krispies m' into components:
      planto: 'ahold'
      brand: 'cocoa krispies' (first part of product name)
      product: 'cocoa krispies m' (full product name including size)
    """
    if pd.isna(product_str):
        return '', '', ''
    
    product_str = str(product_str).strip()
    
    if '|' in product_str:
        parts = product_str.split('|', 1)
        planto = parts[0].strip()
        product_full = parts[1].strip()
    else:
        planto = ''
        product_full = product_str
    
    tokens = product_full.split()
    if len(tokens) > 1 and len(tokens[-1]) <= 2 and tokens[-1].upper() in ['S', 'M', 'L', 'XL', 'XXL']:
        brand = ' '.join(tokens[:-1])
    else:
        brand = product_full
    
    return planto, brand, product_full


# =========================================================================
# SECTION 2: FILE LOADING & DATA PREPARATION
# =========================================================================

def read_model_stat_csv(filepath):
    """Read model stat CSV and return DataFrame with cleaned column names."""
    try:
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip()
        print(f"Successfully loaded: {filepath}")
        return df
    except Exception as e:
        print(f"Error loading file {filepath}: {e}")
        return None


def normalize_columns(df, df_name="dataframe"):
    """Apply normalization to Product, Manufacturer, and Category columns."""
    if 'Product' in df.columns:
        df['Product_norm'] = df['Product'].apply(_norm_product_key)
    else:
        df['Product_norm'] = ""

    if 'Manufacturer' in df.columns:
        df['Manufacturer_norm'] = df['Manufacturer'].apply(_norm_text)
    else:
        df['Manufacturer_norm'] = ""

    if 'Category' in df.columns:
        df['Category_norm'] = df['Category'].apply(_norm_text)
    else:
        df['Category_norm'] = ""
    
    return df


# =========================================================================
# SECTION 3: DATA MERGING & DIAGNOSTICS
# =========================================================================

def prepare_merge_keys(join_keys):
    """Convert join keys to use normalized product if 'Product' is in the list."""
    return [k if k != 'Product' else '__join_Product' for k in join_keys]


def deduplicate_dataframe(df, join_keys):
    """Remove duplicate rows based on join keys and report dropped count."""
    before = len(df)
    df = df.drop_duplicates(subset=join_keys, keep='first')
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} duplicate rows based on join keys.")
    return df


def merge_datasets(df_prev, df_curr, join_keys):
    """Merge previous and current datasets with right join (keep all current rows)."""
    join_keys_for_merge = prepare_merge_keys(join_keys)
    df_prev['__join_Product'] = df_prev['Product_norm']
    df_curr['__join_Product'] = df_curr['Product_norm']
    
    df_prev = deduplicate_dataframe(df_prev, join_keys_for_merge)
    
    df = pd.merge(
        df_prev,
        df_curr,
        on=join_keys_for_merge,
        suffixes=("_Previous", "_Current"),
        how="right"
    )
    
    if '__join_Product' in df.columns:
        df['Product'] = df['__join_Product']
    
    print(f"Merged rows: {df.shape[0]}")
    return df


def coalesce_series(df, candidates, default=''):
    """Return first non-null series from candidates, or default series."""
    for c in candidates:
        if c in df.columns:
            return df[c].fillna('').astype(str)
    return pd.Series([default] * len(df))


def create_normalized_columns(df):
    """Create canonical normalized columns for Product, Manufacturer, Category."""
    if '__join_Product' in df.columns:
        df['Product_norm'] = df['__join_Product'].astype(str)
    else:
        df['Product_norm'] = coalesce_series(df, ['Product_norm_Current', 'Product_norm_Previous', 'Product_norm'])

    df['Manufacturer_norm'] = coalesce_series(df, ['Manufacturer_norm_Current', 'Manufacturer_norm_Previous', 'Manufacturer_norm'])
    df['Category_norm'] = coalesce_series(df, ['Category_norm_Current', 'Category_norm_Previous', 'Category_norm'])
    
    return df


def compute_key_tuples(df, join_keys):
    """Compute set of join-key tuples from DataFrame."""
    keys = set()
    for _, r in df[join_keys].drop_duplicates().iterrows():
        keys.add(tuple(str(r[k]).strip() for k in join_keys))
    return keys


def print_merge_diagnostics(df_prev, df_curr, join_keys):
    """Print diagnostic information about merge status and data mismatch."""
    prev_keys = compute_key_tuples(df_prev, join_keys)
    curr_keys = compute_key_tuples(df_curr, join_keys)
    only_prev = prev_keys - curr_keys
    only_curr = curr_keys - prev_keys

    print(f"Unique join-key combos — prev: {len(prev_keys)}, curr: {len(curr_keys)}")
    print(f"Only in previous: {len(only_prev)} rows; Only in current: {len(only_curr)} rows")

    if len(only_prev) > 0:
        print('\nExamples (only in previous):')
        for i, t in enumerate(list(only_prev)[:10], 1):
            print(f" {i}. {t}")

    if len(only_curr) > 0:
        print('\nExamples (only in current):')
        for i, t in enumerate(list(only_curr)[:10], 1):
            print(f" {i}. {t}")

    prev_products = set(df_prev['Product'].astype(str).str.strip().unique())
    curr_products = set(df_curr['Product'].astype(str).str.strip().unique())
    prod_only_prev = sorted(list(prev_products - curr_products))
    prod_only_curr = sorted(list(curr_products - prev_products))
    
    print(f"\nDistinct Product values — prev: {len(prev_products)}, curr: {len(curr_products)}")
    print(f"Products only in previous: {len(prod_only_prev)}; only in current: {len(prod_only_curr)}")
    
    if prod_only_prev:
        print('\nSample Products only in previous (up to 10):')
        for p in prod_only_prev[:10]:
            print(' -', p)
    
    if prod_only_curr:
        print('\nSample Products only in current (up to 10):')
        for p in prod_only_curr[:10]:
            print(' -', p)

    try:
        prev_pn = set(df_prev['Product_norm'].unique())
        curr_pn = set(df_curr['Product_norm'].unique())
        common_pn = prev_pn & curr_pn
        print(f"\nNormalized Product overlap — prev_norm: {len(prev_pn)}, curr_norm: {len(curr_pn)}, intersection: {len(common_pn)}")
        if len(list(common_pn)) > 0:
            print('\nSample normalized common products (up to 10):')
            for p in list(common_pn)[:10]:
                print(' -', p)
    except Exception:
        pass


# =========================================================================
# SECTION 4: R-SQUARE (R²) EVALUATION
# =========================================================================

def normalize_metric_columns(df, metric_cols):
    """Normalize metric column names to expected format (case-insensitive match)."""
    for expected in metric_cols:
        if expected not in df.columns:
            matches = [c for c in df.columns if c.strip().lower() == expected.strip().lower()]
            if matches:
                df = df.rename(columns={matches[0]: expected})
    return df


def ensure_numeric_columns(df, columns):
    """Convert columns to numeric, coercing errors to NaN."""
    for col in columns:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    return df


def compute_rsquare_flags(df):
    """Compute R² absolute and relative change flags."""
    # Absolute R² flag (>= 0.70 is PASS)
    def rsq_flag_fn(x):
        if pd.isna(x):
            return "MISSING"
        return "PASS" if x >= 0.70 else "FAIL"

    df["Rsquare_Flag"] = df["Rsquare_Current"].apply(rsq_flag_fn)

    # Delta R² (relative change from previous to current)
    df["Delta_Rsquare"] = (df["Rsquare_Previous"] - df["Rsquare_Current"]) / df["Rsquare_Previous"]
    df.loc[df["Rsquare_Previous"] == 0, "Delta_Rsquare"] = pd.NA

    def delta_rsquare_flag(x):
        if pd.isna(x):
            return "MISSING"
        if x > 0.05:
            return "FAIL"
        elif 0 < x <= 0.05:
            return "WARNING"
        else:
            return "PASS"

    df["Delta_Rsquare_Flag"] = df["Delta_Rsquare"].apply(delta_rsquare_flag)
    return df


# =========================================================================
# SECTION 5: MAPE EVALUATION
# =========================================================================

def compute_mape_flags(df):
    """Compute MAPE absolute and relative change flags."""
    # Absolute MAPE threshold (>30 is FAIL)
    def mape_flag_fn(x):
        if pd.isna(x):
            return "MISSING"
        return "FAIL" if x > 30 else "PASS"

    df["MAPE_Flag"] = df["MAPE_Current"].apply(mape_flag_fn)

    # Delta MAPE (current - previous)
    df["Delta_MAPE"] = df["MAPE_Current"] - df["MAPE_Previous"]

    def delta_mape_flag(x):
        if pd.isna(x):
            return "MISSING"
        if x > 5:
            return "FAIL"
        elif 2 < x <= 5:
            return "WARNING"
        else:
            return "PASS"

    df["Delta_MAPE_Flag"] = df["Delta_MAPE"].apply(delta_mape_flag)
    return df


# =========================================================================
# SECTION 6: METRIC CALCULATIONS & ADS DATA & SMAPE CALCULATION
# =========================================================================

def calculate_smape(actual, forecast):
    """
    Calculate SMAPE (Symmetric Mean Absolute Percentage Error):
    SMAPE = |Actual - Forecast| / ((|Actual| + |Forecast|) / 2) * 100
    """
    return (np.abs(actual - forecast) / ((np.abs(actual) + np.abs(forecast)) / 2)) * 100


def _row_smape(actual, forecast):
    """Calculate SMAPE for a single row, handling divide-by-zero."""
    if pd.isna(actual) or pd.isna(forecast):
        return np.nan
    denom = (abs(actual) + abs(forecast)) / 2
    return np.nan if denom == 0 else abs(actual - forecast) / denom * 100


def map_ads_columns(df_ads, join_keys):
    """Map ADS column names to expected join keys (handles synonyms)."""
    lowcols = {c.lower(): c for c in df_ads.columns}
    ads_col_map = {}
    
    for jk in join_keys:
        jk_lower = jk.lower()
        if jk_lower in lowcols:
            ads_col_map[jk] = lowcols[jk_lower]
        elif jk_lower == 'manufacturer' and 'brand' in lowcols:
            ads_col_map[jk] = lowcols['brand']
        elif jk_lower == 'category':
            for candidate in ['sub_category', 'super_category', 'sub-category', 'super-category', 'category']:
                if candidate in lowcols:
                    ads_col_map[jk] = lowcols[candidate]
                    break
        elif jk_lower == 'product' and 'product' in lowcols:
            ads_col_map[jk] = lowcols['product']
    
    return ads_col_map


def prepare_ads_for_merge(df_ads, join_keys, actual_col, pred_col):
    """Prepare ADS data by normalizing columns and computing weighted SMAPE."""
    # Normalize Product in ADS
    if 'Product' in df_ads.columns:
        df_ads['Product'] = df_ads['Product'].astype(str).apply(
            lambda s: re.sub(r'^wkkc\s+', '', s.strip(), flags=re.IGNORECASE)
        )
        df_ads['Product_norm'] = df_ads['Product'].apply(_norm_product_key)
    else:
        df_ads['Product_norm'] = ""

    # Normalize other columns
    if 'Manufacturer' in df_ads.columns or any('brand' in c.lower() for c in df_ads.columns):
        brand_col = next((c for c in df_ads.columns if c.lower() == 'brand'), None)
        if brand_col:
            df_ads['Manufacturer_norm'] = df_ads[brand_col].apply(_norm_text)
        else:
            df_ads['Manufacturer_norm'] = ""
    else:
        df_ads['Manufacturer_norm'] = ""

    cat_col = next((c for c in df_ads.columns if c.lower() in ['sub_category', 'super_category', 'category']), None)
    if cat_col:
        df_ads['Category_norm'] = df_ads[cat_col].apply(_norm_text)
    else:
        df_ads['Category_norm'] = ""

    # Select columns for merge (Product_norm preferred, then other available normalized keys)
    merge_cols = ['Product_norm'] if 'Product_norm' in df_ads.columns else []
    for key in ['Manufacturer_norm', 'Category_norm']:
        if key in df_ads.columns and key not in merge_cols:
            merge_cols.append(key)

    if not merge_cols:
        return pd.DataFrame()

    # Prepare subset and convert to numeric
    ads_subset = df_ads[merge_cols + [actual_col, pred_col]].copy()
    ads_subset[actual_col] = pd.to_numeric(ads_subset[actual_col], errors='coerce').fillna(0)
    ads_subset[pred_col] = pd.to_numeric(ads_subset[pred_col], errors='coerce').fillna(0)

    # Compute per-row SMAPE
    ads_subset['_SMAPE_row'] = ads_subset.apply(
        lambda r: _row_smape(r[actual_col], r[pred_col]), axis=1
    )

    # Aggregate by normalized keys
    grouped = ads_subset.groupby(merge_cols, dropna=False).agg(
        _Actual_sum=(actual_col, 'sum'),
        _Forecast_sum=(pred_col, 'sum'),
        _SMAPE_weighted_num=('_SMAPE_row', lambda s: (s * ads_subset.loc[s.index, actual_col]).sum()),
        _Actual_for_weight=(actual_col, 'sum')
    ).reset_index()

    # Compute weighted SMAPE
    def _compute_weighted_smape(row):
        denom = row['_Actual_for_weight']
        return np.nan if denom == 0 or pd.isna(denom) else row['_SMAPE_weighted_num'] / denom

    grouped['SMAPE'] = grouped.apply(_compute_weighted_smape, axis=1)
    
    ads_for_merge = grouped.rename(columns={'_Actual_sum': 'Actual', '_Forecast_sum': 'Forecast'})
    return ads_for_merge[merge_cols + ['Actual', 'Forecast', 'SMAPE']]


def merge_ads_and_compute_smape(df, ads_path, join_keys):
    """Load ADS, merge with main data, and compute SMAPE metrics."""
    df_ads = None
    try:
        df_ads = read_model_stat_csv(ads_path)
    except Exception:
        df_ads = None

    if df_ads is None:
        print(f"ADS file not found at {ads_path}; SMAPE not calculated.")
        df['SMAPE'] = np.nan
        return df

    # Find actual/predicted column names
    actual_col = next((c for c in df_ads.columns if c.strip().lower() == 'base_sales'), None)
    pred_col = next((c for c in df_ads.columns if c.strip().lower() == 'predicted_sales'), None)

    if not actual_col or not pred_col:
        print("ADS file found but missing 'BASE_SALES' or 'PREDICTED_SALES' columns; SMAPE not calculated.")
        df['SMAPE'] = np.nan
        return df

    # Prepare ADS for merge
    ads_for_merge = prepare_ads_for_merge(df_ads, join_keys, actual_col, pred_col)

    if ads_for_merge.empty:
        print('No usable join keys in ADS; SMAPE not calculated.')
        df['SMAPE'] = np.nan
        return df

    # Merge on Product_norm if available
    if 'Product_norm' in df.columns and 'Product_norm' in ads_for_merge.columns:
        df = pd.merge(df, ads_for_merge, on=['Product_norm'], how='left')
    else:
        print('No common normalized keys available for ADS merge; SMAPE will remain NO_DATA.')
        df['SMAPE'] = np.nan
        return df

    # Ensure numeric and compute SMAPE
    df['Actual'] = pd.to_numeric(df.get('Actual'), errors='coerce')
    df['Forecast'] = pd.to_numeric(df.get('Forecast'), errors='coerce')
    
    df['SMAPE'] = np.nan
    mask = df['Actual'].notna() & df['Forecast'].notna()
    if mask.any():
        df.loc[mask, 'SMAPE'] = calculate_smape(df.loc[mask, 'Actual'], df.loc[mask, 'Forecast'])

    return df


def compute_smape_flag(df):
    """Compute SMAPE quality flags."""
    def smape_flag(x):
        if pd.isna(x):
            return 'NO_DATA'
        if x <= 25:
            return "PASS"
        elif 25 < x <= 35:
            return "WARNING"
        else:
            return "FAIL"

    df["SMAPE_Flag"] = df["SMAPE"].apply(smape_flag)
    return df


# =========================================================================
# SECTION 7: OUTPUT FINALIZATION & EXPORT
# =========================================================================

def normalize_mape_column_names(df):
    """Normalize duplicate MAPE column names from source files."""
    if 'Mape_Previous' in df.columns and 'MAPE_Previous' not in df.columns:
        df['MAPE_Previous'] = df['Mape_Previous']
    if 'Mape_Current' in df.columns and 'MAPE_Current' not in df.columns:
        df['MAPE_Current'] = df['Mape_Current']
    return df


def add_product_components(df):
    """Split Product into planto, brand, product components."""
    product_splits = df['Product'].apply(lambda x: pd.Series(split_product(x), index=['planto', 'brand', 'product']))
    df['planto'] = product_splits['planto']
    df['brand'] = product_splits['brand']
    df['product'] = product_splits['product']
    return df


def select_and_rename_output_columns(df):
    """Select output columns and apply friendly naming."""
    keep = [
        'Business_Unit', 'Market', 'Channel_Retailer', 'Region', 'Manufacturer', 'Category', 
        'planto', 'brand', 'product',
        'Version_ID_Previous', 'Rsquare_Previous', 'MAPE_Previous', 'Stage_Previous',
        'Version_ID_Current', 'Rsquare_Current', 'MAPE_Current', 'Stage_Current',
        'Delta_Rsquare', 'Delta_Rsquare_Flag', 'Rsquare_Flag',
        'Delta_MAPE', 'Delta_MAPE_Flag', 'MAPE_Flag',
        'SMAPE', 'SMAPE_Flag', 'merge_status'
    ]

    # Add missing columns as NA
    for c in keep:
        if c not in df.columns:
            df[c] = pd.NA

    clean = df[keep].copy()

    rename_map = {
        'Rsquare_Previous': 'Rsq_Previous',
        'Rsquare_Current': 'Rsq_Current',
        'Delta_Rsquare': 'Delta_Rsq',
        'Delta_Rsquare_Flag': 'Delta_Rsq_Flag',
    }

    clean = clean.rename(columns=rename_map)
    return clean


def save_output_file(df, out_path="model_robustness_output.csv"):
    """Save DataFrame to CSV with fallback handling for file lock/permission errors."""
    try:
        df.to_csv(out_path, index=False)
        return out_path
    except PermissionError:
        # Fallback: try alternate name with timestamp
        fallback = out_path.replace('.csv', f'_fallback_{int(time.time())}.csv')
        try:
            df.to_csv(fallback, index=False)
            return fallback
        except Exception:
            # Last resort: save to temp directory
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, 'model_robustness_output.csv')
            df.to_csv(temp_path, index=False)
            print(f"Warning: Could not write to workspace; saved to temp: {temp_path}")
            return temp_path


def finalize_and_save(df_in, out_path="model_robustness_output.csv"):
    """
    Final processing: add merge status, split products, select/rename columns, save output.
    Returns the final clean DataFrame.
    """
    df_local = df_in.copy()

    # Add merge status (matched if previous data exists)
    df_local['merge_status'] = np.where(df_local.get('Rsquare_Previous').notna(), 'matched', 'current_only')

    # Normalize MAPE column names
    df_local = normalize_mape_column_names(df_local)

    # Split Product into components
    df_local = add_product_components(df_local)

    # Select and rename output columns
    clean = select_and_rename_output_columns(df_local)

    # Save to file
    saved_path = save_output_file(clean, out_path)

    # Print summary
    total = len(clean)
    matched = int((clean['merge_status'] == 'matched').sum())
    current_only = int((clean['merge_status'] == 'current_only').sum())
    print(f"Final output rows: {total} (matched: {matched}, current_only: {current_only})")
    print(f"Output saved as {saved_path}")

    return clean


# =========================================================================
# SECTION 8: MAIN ORCHESTRATION FUNCTION
# =========================================================================

def evaluate_model_performance(prev_csv, curr_csv):
    """
    Main orchestration function:
    1. Load and normalize previous/current CSV files
    2. Merge data using normalized join keys
    3. Compute R² metrics and flags
    4. Compute MAPE metrics and flags
    5. Load ADS and compute SMAPE
    6. Finalize and export results
    """

    # Load data
    print("\n[1/6] Loading data...")
    df_prev = read_model_stat_csv(prev_csv)
    df_curr = read_model_stat_csv(curr_csv)

    if df_prev is None or df_curr is None:
        raise FileNotFoundError("Could not read one or both input CSVs")

    # Normalize columns
    print("[2/6] Normalizing columns...")
    df_prev = normalize_columns(df_prev)
    df_curr = normalize_columns(df_curr)

    # Define join keys
    join_keys = [
        "Business_Unit", "Market", "Channel_Retailer",
        "Region", "Manufacturer", "Category", "Product"
    ]

    # Merge datasets
    print("[3/6] Merging datasets...")
    df = merge_datasets(df_prev, df_curr, join_keys)
    df = create_normalized_columns(df)
    print_merge_diagnostics(df_prev, df_curr, join_keys)

    # Normalize metric column names and convert to numeric
    print("[4/6] Computing R² metrics...")
    df = normalize_metric_columns(df, ["Rsquare_Previous", "Rsquare_Current", "Mape_Previous", "Mape_Current"])
    df = ensure_numeric_columns(df, ["Rsquare_Previous", "Rsquare_Current", "Mape_Previous", "Mape_Current"])
    
    # Compute R² flags
    df = compute_rsquare_flags(df)

    # Normalize MAPE references
    df["MAPE_Previous"] = df.get("Mape_Previous")
    df["MAPE_Current"] = df.get("Mape_Current")

    # Compute MAPE flags
    print("[5/6] Computing MAPE metrics...")
    df = compute_mape_flags(df)

    # Merge ADS and compute SMAPE
    print("[6/6] Computing SMAPE (ADS merge)...")
    ads_path = r"c:\Users\ria.a.mittal\Downloads\Model Refresh\ADS.csv"
    df = merge_ads_and_compute_smape(df, ads_path, join_keys)
    df = compute_smape_flag(df)

    # Finalize and save
    print("\nFinalizing output...")
    final_clean_df = finalize_and_save(df)

    return final_clean_df


# =========================================================================
# SECTION 9: ENTRY POINT
# =========================================================================

if __name__ == "__main__":
    final_df = evaluate_model_performance(
        "model_stat_previous.csv",
        "model_stat_current.csv"
    )
    print("\n" + "="*50)
    print("Sample output (first 5 rows):")
    print("="*50)
    print(final_df.head())

