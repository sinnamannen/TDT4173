"""
ORDER PREDICTION MODEL - 1 YEAR WINDOW (8 FEATURES)
====================================================
Predicts if NEW purchase orders will be PLACED for a material in the next year.

CONFIGURATION:
  - Historical window: 1 YEAR (only previous year)
  - Group 3 materials: first_year_observed <= 2023
  - NEW: Also includes materials first_year_observed == 2024 for 2025 predictions!
  - Training data: Up to 2023
  - Predictions start: first_year + 1

Target: Were NEW purchase orders placed in prediction year?

Performance: Testing with 1-year window and 8 features!
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, accuracy_score


def create_features(rm_id, prediction_year, df_group3, material_years):
    """
    Create features for a single material-year combination.
    
    **KEY CHANGE:** Uses 1-year historical window (only previous year)
    
    Args:
        rm_id: Raw material ID
        prediction_year: Year to predict
        df_group3: Historical data (filtered to group 3 materials)
        material_years: Dict mapping rm_id to set of years with ORDERS placed
    
    Returns:
        Dictionary of features or None if insufficient data
    """
    active_years = material_years.get(rm_id, set())
    
    # Get data from the LAST 1 YEAR only (rolling window)
    window_start_year = prediction_year - 1
    window_end_year = prediction_year - 1
    
    hist_data = df_group3[
        (df_group3['rm_id'] == rm_id) & 
        (df_group3['year'] >= window_start_year) &
        (df_group3['year'] <= window_end_year)
    ].copy()
    
    if len(hist_data) == 0:
        return None
    
    # Calculate cutoff date (Dec 31 of year before prediction)
    year = prediction_year - 1
    cutoff_date = pd.Timestamp(f'{year}-12-31')
    
    # Filter data up to cutoff date
    hist_data_cutoff = hist_data[hist_data['date_arrival'] <= cutoff_date]
    
    if len(hist_data_cutoff) == 0:
        return None
    
    # --- FEATURE ENGINEERING ---
    features = {
        'rm_id': rm_id,
        'prediction_year': prediction_year,
    }
    
    # === TARGET: Were NEW PURCHASE ORDERS placed in prediction_year? ===
    features['target'] = 1 if prediction_year in active_years else 0
    
    # === 8 FEATURES ===
    
    # 1. Days since last delivery
    last_delivery_date = hist_data_cutoff['date_arrival'].max()
    features['days_since_last_delivery'] = (cutoff_date - last_delivery_date).days
    
    # 2. Days since last purchase order
    last_order_date = hist_data_cutoff['created_date_time'].max()
    if pd.notna(last_order_date):
        features['days_since_last_purchase_order'] = (cutoff_date - last_order_date).days
    else:
        features['days_since_last_purchase_order'] = np.nan
    
    # 3. Weight in last 3 months
    three_months_ago = cutoff_date - timedelta(days=90)
    recent_data = hist_data_cutoff[hist_data_cutoff['date_arrival'] > three_months_ago]
    features['weight_last_3_months'] = recent_data['net_weight'].sum()
    
    # 4. Last 3m weight vs historical average (within the 1-year window)
    historical_3m_weights = []
    for y in hist_data_cutoff['year'].unique():
        year_data = hist_data_cutoff[hist_data_cutoff['year'] == y]
        for quarter_start_month in [1, 4, 7, 10]:
            quarter_data = year_data[
                (year_data['date_arrival'].dt.month >= quarter_start_month) &
                (year_data['date_arrival'].dt.month < quarter_start_month + 3)
            ]
            if len(quarter_data) > 0:
                historical_3m_weights.append(quarter_data['net_weight'].sum())
    
    avg_historical_3m_weight = np.mean(historical_3m_weights) if len(historical_3m_weights) > 0 else 0
    
    if avg_historical_3m_weight > 0:
        features['weight_last_3m_vs_avg_historical_3m'] = features['weight_last_3_months'] / avg_historical_3m_weight
    else:
        features['weight_last_3m_vs_avg_historical_3m'] = 0
    
    # 5. Number of deliveries in last 3 months
    features['num_deliveries_last_3_months'] = len(recent_data)
    
    # 6. Number of orders in last 3 months
    orders_last_3m = hist_data_cutoff[
        (hist_data_cutoff['created_date_time'].notna()) &
        (hist_data_cutoff['created_date_time'] > three_months_ago)
    ]
    features['num_orders_last_3_months'] = orders_last_3m['purchase_order_id'].nunique()
    
    # 7. Average days between deliveries in last year (only gaps between deliveries)
    twelve_months_ago = cutoff_date - timedelta(days=365)
    deliveries_last_year = hist_data_cutoff[hist_data_cutoff['date_arrival'] > twelve_months_ago].copy()
    deliveries_last_year = deliveries_last_year.sort_values('date_arrival')
    
    if len(deliveries_last_year) > 1:
        gaps_last_year = deliveries_last_year['date_arrival'].diff().dt.days.dropna()
        features['avg_days_between_deliveries_last_year'] = gaps_last_year.mean()
    elif len(deliveries_last_year) == 1:
        features['avg_days_between_deliveries_last_year'] = 365
    else:
        features['avg_days_between_deliveries_last_year'] = 365
    
    # 8. Average gap including start/end of year edges
    #    Includes (start_of_year → first_delivery) and (last_delivery → end_of_year)
    year_start = pd.Timestamp(f"{year}-01-01")
    year_end = pd.Timestamp(f"{year}-12-31")
    deliveries = hist_data_cutoff.sort_values("date_arrival")["date_arrival"]
    
    if len(deliveries) > 0:
        full_timeline = [year_start] + list(deliveries) + [year_end]
        gaps_incl_edges = pd.Series(full_timeline).diff().dt.days.dropna()
        features["avg_gap_including_edges"] = gaps_incl_edges.mean()
    else:
        features["avg_gap_including_edges"] = 365
    
    return features


def train_model_and_generate_all_predictions(pathRecivalPurches, pathActiveYears, output_path):
    """
    Train the ORDER prediction model AND generate predictions for all historical years + 2025.
    
    Args:
        pathRecivalPurches: Path to merged data CSV
        pathActiveYears: Path to active years CSV
        output_path: Path to save all predictions CSV
    
    Returns:
        best_model: Trained XGBoost model
        df_all_predictions: DataFrame with all predictions (historical + 2025)
        feature_cols: List of feature column names
    """
    # Load data
    print("Loading data...")
    RecivalPurches_df = pd.read_csv(pathRecivalPurches)
    active_years_df = pd.read_csv(pathActiveYears)
    
    # Convert date columns to datetime
    RecivalPurches_df['date_arrival'] = pd.to_datetime(RecivalPurches_df['date_arrival'])
    RecivalPurches_df['created_date_time'] = pd.to_datetime(RecivalPurches_df['created_date_time'], errors='coerce')
    
    # Filter to materials with first appearance in 2023 or earlier (Group 3 for 1-year window)
    # For TRAINING only
    group3_materials = active_years_df[active_years_df['first_year_observed'] <= 2023]['rm_id'].values
    
    # For 2025 PREDICTIONS, also include materials first observed in 2024
    materials_2024_new = active_years_df[active_years_df['first_year_observed'] == 2024]['rm_id'].values
    
    print(f"\nGroup 3 materials (for training): {len(group3_materials)}")
    print(f"New materials in 2024 (for 2025 predictions): {len(materials_2024_new)}")
    print(f"New material IDs: {sorted(materials_2024_new.astype(int).tolist())}")
    
    # Filter receivals data to Group 3 materials for training
    df_group3 = RecivalPurches_df[RecivalPurches_df['rm_id'].isin(group3_materials)].copy()
    
    # For predictions, include ALL materials (Group 3 + 2024 new materials)
    all_materials = np.concatenate([group3_materials, materials_2024_new])
    df_all_materials = RecivalPurches_df[RecivalPurches_df['rm_id'].isin(all_materials)].copy()
    
    # Define "active years" based on ORDER CREATION
    print("\nDefining 'active years' based on ORDER PLACEMENT...")
    
    # Filter to rows with valid order creation dates
    df_with_orders = df_all_materials[df_all_materials['created_date_time'].notna()].copy()
    
    # Extract year from order creation date
    df_with_orders['order_year'] = df_with_orders['created_date_time'].dt.year
    
    # Get unique materials and years they PLACED ORDERS
    material_years = df_with_orders.groupby('rm_id')['order_year'].apply(
        lambda x: set(x.unique())
    ).to_dict()
    
    print(f"Total materials with order history: {len(material_years)}")
    
    # Create full dataset (for ALL years, including 2024 and 2025)
    all_data = []
    
    print("\nCreating full dataset (historical + 2024 + 2025)...")
    
    # For Group 3 materials: predictions from first_year + 1 onwards
    for rm_id in group3_materials:
        if rm_id not in material_years:
            continue
        
        active_years = material_years[rm_id]
        first_year = min(active_years)
        
        # Create examples for all years where we have 1+ years of history
        # Go up to 2025 (inclusive) to get predictions for all historical years + 2025
        for prediction_year in range(first_year + 1, 2026):
            features = create_features(rm_id, prediction_year, df_all_materials, material_years)
            if features is not None:
                all_data.append(features)
    
    # For NEW 2024 materials: ONLY predict 2025 using 2024 data
    print("\nAdding 2025 predictions for new 2024 materials...")
    for rm_id in materials_2024_new:
        # Use 2024 as the historical year to predict 2025
        features = create_features(rm_id, 2025, df_all_materials, material_years)
        if features is not None:
            all_data.append(features)
            print(f"  ✓ Material {int(rm_id)}: 2025 prediction added (using 2024 data)")
    
    # Create DataFrame
    df_all = pd.DataFrame(all_data)
    print(f"\nFull dataset created: {len(df_all)} examples")
    print(f"  - Historical (up to 2024): {len(df_all[df_all['prediction_year'] <= 2024])} examples")
    print(f"  - 2025 predictions: {len(df_all[df_all['prediction_year'] == 2025])} examples")
    
    # Feature columns (8 features as specified)
    feature_cols = [
        'weight_last_3m_vs_avg_historical_3m',
        'days_since_last_delivery',
        'avg_days_between_deliveries_last_year',
        'weight_last_3_months',
        'num_deliveries_last_3_months',
        'num_orders_last_3_months',
        'days_since_last_purchase_order',
        'avg_gap_including_edges'
    ]
    
    # Train on all data up to 2023 (ONLY Group 3 materials)
    df_train = df_all[df_all['prediction_year'] <= 2023].copy()
    X_train = df_train[feature_cols]
    y_train = df_train['target']
    
    print(f"\n" + "=" * 80)
    print("TRAINING MODEL")
    print("=" * 80)
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Target distribution (orders placed):")
    print(f"  0 (No orders): {(y_train == 0).sum()} ({100*(y_train == 0).sum()/len(y_train):.1f}%)")
    print(f"  1 (Orders placed): {(y_train == 1).sum()} ({100*(y_train == 1).sum()/len(y_train):.1f}%)")
    
    # Hyperparameter tuning
    print("\nTraining model with hyperparameter tuning...")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.3],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    xgb_base = XGBClassifier(random_state=42, eval_metric='logloss')
    grid_search = GridSearchCV(xgb_base, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    # Evaluate on 2024 test set (ONLY Group 3 materials)
    print("\n" + "=" * 80)
    print("TEST SET PERFORMANCE (2024) - GROUP 3 MATERIALS ONLY")
    print("=" * 80)
    
    df_test = df_all[df_all['prediction_year'] == 2024].copy()
    X_test = df_test[feature_cols]
    y_test = df_test['target']
    test_rm_ids = df_test['rm_id'].values
    
    y_test_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"\n⭐ ACCURACY: {accuracy:.4f} ({100*accuracy:.2f}%)")
    
    test_cm = confusion_matrix(y_test, y_test_pred)
    tn_test, fp_test, fn_test, tp_test = test_cm.ravel()
    
    print("\nCONFUSION MATRIX:")
    error_table = pd.DataFrame({
        'Metric': [
            'True Negatives (TN)',
            'False Positives (FP)',
            'False Negatives (FN)',
            'True Positives (TP)',
            '',
            'Total Predictions',
            'Total Errors',
            '',
            'Precision',
            'Recall',
            'F1-Score'
        ],
        'Value': [
            tn_test,
            fp_test,
            fn_test,
            tp_test,
            '',
            tn_test + fp_test + fn_test + tp_test,
            fp_test + fn_test,
            '',
            f"{tp_test / (tp_test + fp_test):.4f}" if (tp_test + fp_test) > 0 else "0.0000",
            f"{tp_test / (tp_test + fn_test):.4f}" if (tp_test + fn_test) > 0 else "0.0000",
            f"{2 * tp_test / (2 * tp_test + fp_test + fn_test):.4f}" if (2 * tp_test + fp_test + fn_test) > 0 else "0.0000"
        ]
    })
    print(error_table.to_string(index=False))
    
    # Identify false predictions
    print("\n" + "=" * 80)
    print("FALSE PREDICTIONS DETAILS")
    print("=" * 80)
    
    false_positives = (y_test_pred == 1) & (y_test.values == 0)
    if false_positives.any():
        fp_rm_ids = test_rm_ids[false_positives]
        print(f"\n❌ False Positives ({len(fp_rm_ids)}): Predicted ORDERS but NONE placed")
        print(f"   Material IDs: {fp_rm_ids.tolist()}")
    else:
        print("\n✓ False Positives: None")
    
    false_negatives = (y_test_pred == 0) & (y_test.values == 1)
    if false_negatives.any():
        fn_rm_ids = test_rm_ids[false_negatives]
        print(f"\n❌ False Negatives ({len(fn_rm_ids)}): Predicted NO ORDERS but orders WERE placed")
        print(f"   Material IDs: {fn_rm_ids.tolist()}")
        print("\n   💡 These are the ones we need to fix! They got orders but we didn't predict it.")
    else:
        print("\n✓ False Negatives: None")
    
    # Feature importance
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE")
    print("=" * 80)
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    print(feature_importance.to_string(index=False))
    
    # Generate predictions for ALL data (historical + 2025)
    print("\n" + "=" * 80)
    print("GENERATING ALL PREDICTIONS (HISTORICAL + 2025)")
    print("=" * 80)
    
    X_all = df_all[feature_cols]
    predictions_all = best_model.predict(X_all)
    probabilities_all = best_model.predict_proba(X_all)[:, 1]
    
    df_all['predicted'] = predictions_all
    df_all['probability'] = probabilities_all
    
    # For 2025, target is unknown (NaN)
    df_all.loc[df_all['prediction_year'] == 2025, 'target'] = np.nan
    
    # Save to CSV with all feature values
    output_cols = ['rm_id', 'prediction_year', 'target', 'predicted', 'probability'] + feature_cols
    df_output = df_all[output_cols].sort_values(['rm_id', 'prediction_year'])
    df_output.to_csv(output_path, index=False)
    
    print(f"\nTotal predictions generated: {len(df_output)}")
    print(f"  - Historical (with actual targets): {df_output['target'].notna().sum()}")
    print(f"  - 2025 (predictions only): {df_output['target'].isna().sum()}")
    print(f"\n✅ All predictions saved to: {output_path}")
    
    # Summary for 2025
    df_2025 = df_all[df_all['prediction_year'] == 2025]
    df_2025_group3 = df_2025[df_2025['rm_id'].isin(group3_materials)]
    df_2025_new = df_2025[df_2025['rm_id'].isin(materials_2024_new)]
    
    print("\n" + "=" * 80)
    print("2025 PREDICTION SUMMARY")
    print("=" * 80)
    print(f"\nTotal materials evaluated: {len(df_2025)}")
    print(f"  - Group 3 materials: {len(df_2025_group3)}")
    print(f"  - New 2024 materials: {len(df_2025_new)}")
    
    print(f"\nOverall:")
    print(f"  Predicted ORDERS will be placed: {df_2025['predicted'].sum()} ({100*df_2025['predicted'].mean():.1f}%)")
    print(f"  Predicted NO orders: {(df_2025['predicted'] == 0).sum()} ({100*(1-df_2025['predicted'].mean()):.1f}%)")
    
    # Show new 2024 materials predictions
    if len(df_2025_new) > 0:
        print("\n" + "=" * 80)
        print("🆕 NEW 2024 MATERIALS - 2025 PREDICTIONS")
        print("=" * 80)
        print("\nMaterials first observed in 2024:")
        new_summary = df_2025_new[['rm_id', 'predicted', 'probability', 
                                    'weight_last_3_months', 'num_deliveries_last_3_months']].sort_values('probability', ascending=False)
        print(new_summary.to_string(index=False))
        
        predicted_active = df_2025_new[df_2025_new['predicted'] == 1]
        print(f"\n💡 {len(predicted_active)} out of {len(df_2025_new)} new materials predicted to receive orders in 2025")
    
    # Show materials predicted to NOT get orders
    print("\n" + "=" * 80)
    print("⚠️  MATERIALS PREDICTED TO NOT RECEIVE ORDERS IN 2025")
    print("=" * 80)
    inactive = df_2025[df_2025['predicted'] == 0].sort_values('probability', ascending=True)[[
        'rm_id', 'probability', 'days_since_last_purchase_order', 
        'days_since_last_delivery', 'weight_last_3_months'
    ]].head(10)
    
    if len(inactive) > 0:
        print(f"\nTop 10 materials predicted INACTIVE (showing up to 10):")
        print(inactive.to_string(index=False))
        print("\n💡 These materials may be discontinued or on hold.")
    else:
        print("\n✅ All materials predicted to receive orders in 2025!")
    
    # Show uncertain predictions (probability between 0.4 and 0.6)
    print("\n" + "=" * 80)
    print("⚠️  UNCERTAIN PREDICTIONS (40-60% probability)")
    print("=" * 80)
    uncertain = df_2025[
        (df_2025['probability'] > 0.4) & 
        (df_2025['probability'] < 0.6)
    ].sort_values('probability')[[
        'rm_id', 'predicted', 'probability', 
        'days_since_last_purchase_order', 'avg_gap_including_edges'
    ]]
    
    if len(uncertain) > 0:
        print(f"\n{len(uncertain)} materials with uncertain predictions:")
        print(uncertain.to_string(index=False))
        print("\n💡 These materials have borderline patterns - monitor closely!")
    else:
        print("\n✅ All predictions are confident (>60% or <40%)!")
    
    print("\n" + "=" * 80)
    
    return best_model, df_all, feature_cols


if __name__ == "__main__":
    print("=" * 80)
    print("ORDER PREDICTION - 1 YEAR WINDOW (8 FEATURES)")
    print("=" * 80)
    print("\nFeatures:")
    print("  1. weight_last_3m_vs_avg_historical_3m")
    print("  2. days_since_last_delivery")
    print("  3. avg_days_between_deliveries_last_year")
    print("  4. weight_last_3_months")
    print("  5. num_deliveries_last_3_months")
    print("  6. num_orders_last_3_months")
    print("  7. days_since_last_purchase_order")
    print("  8. avg_gap_including_edges")
    print("\n🆕 NEW: Also includes 2025 predictions for materials first observed in 2024!\n")
    
    # File paths - UPDATE THESE TO YOUR PATHS
    pathRecivalPurches = r'C:\Users\augusths\OneDrive - NTNU\Maskinlæring i praksis\Project 2\append_consulting_project\data\kernel\PurchesRecivalsMerged.csv'
    pathActiveYears = r'C:\Users\augusths\OneDrive - NTNU\Maskinlæring i praksis\Project 2\append_consulting_project\DataExploration\df_ActiveYears.csv'
    output_path = r'C:\Users\augusths\OneDrive - NTNU\Maskinlæring i praksis\Project 2\append_consulting_project\predictions_1year_8features_all_historical.csv'
    
    # Train model and generate all predictions
    best_model, df_all_predictions, feature_cols = train_model_and_generate_all_predictions(
        pathRecivalPurches, 
        pathActiveYears,
        output_path
    )
    
    print("\n" + "=" * 80)
    print("✅ COMPLETE!")
    print("=" * 80)
    print(f"\nModel trained and all predictions saved to:")
    print(f"  {output_path}")
    print("\nThis file includes:")
    print("  - All historical predictions (with actual targets)")
    print("  - 2025 predictions for Group 3 materials (target = NaN)")
    print("  - 2025 predictions for NEW 2024 materials (target = NaN)")
    print("  - All 8 feature values for each prediction")
    print("\n" + "=" * 80)