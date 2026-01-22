"""
AI-Powered Anomaly Detector for Drone Telemetry
Machine learning and deep learning-based anomaly detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AnomalyType(Enum):
    """Anomaly types."""
    BATTERY_CRITICAL = "BATTERY_CRITICAL"
    MOTOR_OVERHEAT = "MOTOR_OVERHEAT"
    ALTITUDE_EXTREME = "ALTITUDE_EXTREME"
    SPEED_DANGEROUS = "SPEED_DANGEROUS"
    VIBRATION_HIGH = "VIBRATION_HIGH"
    GPS_DRIFT = "GPS_DRIFT"
    PRESSURE_ANOMALY = "PRESSURE_ANOMALY"
    STATISTICAL_OUTLIER = "STATISTICAL_OUTLIER"
    PATTERN_ANOMALY = "PATTERN_ANOMALY"


@dataclass
class Anomaly:
    """Anomaly data structure."""
    timestamp: Any
    anomaly_type: AnomalyType
    parameter: str
    value: float
    threshold: Optional[Tuple[float, float]] = None
    confidence: float = 0.0
    severity: str = "MEDIUM"
    description: str = ""
    recommendation: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp,
            'anomaly_type': self.anomaly_type.value,
            'parameter': self.parameter,
            'value': self.value,
            'threshold_min': self.threshold[0] if self.threshold else None,
            'threshold_max': self.threshold[1] if self.threshold else None,
            'confidence': self.confidence,
            'severity': self.severity,
            'description': self.description,
            'recommendation': self.recommendation
        }


class AIAnomalyDetector:
    """
    AI-based anomaly detection system.
    
    Uses multiple ML algorithms and makes decisions by consensus.
    """
    
    def __init__(self, use_advanced_models: bool = True):
        """
        Initialize AI anomaly detector.
        
        Args:
            use_advanced_models: Use advanced ML models (recommended True)
        """
        self.use_advanced_models = use_advanced_models
        self.models: Dict[str, Any] = {}
        self.scalers: Dict[str, Any] = {}
        self.anomalies: List[Anomaly] = []
        
        # Special thresholds for Baykar TB2
        self.TB2_THRESHOLDS = {
            'altitude_m': {'min': 0, 'max': 8200, 'critical_max': 8500},
            'speed_mps': {'min': 0, 'max': 70, 'critical_max': 75},
            'battery_percent': {'min': 15, 'max': 100, 'critical_min': 10},
            'motor_temp_c': {'min': 20, 'max': 85, 'critical_max': 90},
            'vibration': {'min': 0, 'max': 4.0, 'critical_max': 5.0},
            'pressure_hpa': {'min': 200, 'max': 1100, 'warning_range': (300, 1050)},
            'vertical_speed_mps': {'min': -15, 'max': 15, 'critical': (-20, 20)}
        }
        
        logger.info(f"AI Anomaly Detector initialized. "
                   f"Advanced models: {use_advanced_models}")
    
    def detect_all_anomalies(self, data: pd.DataFrame, 
                           features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Run all anomaly detection methods.
        
        Args:
            data: Telemetry data
            features: Features to use (None for all numeric)
        
        Returns:
            pd.DataFrame: Data with anomaly markers
        """
        logger.info("Running all anomaly detection methods...")
        
        try:
            df = data.copy()
            self.anomalies.clear()
            
            # 1. Threshold-based anomaly detection
            logger.info("  1. Threshold-based anomaly detection...")
            threshold_anomalies = self._detect_threshold_anomalies(df)
            self.anomalies.extend(threshold_anomalies)
            
            # 2. Statistical anomaly detection
            logger.info("  2. Statistical anomaly detection...")
            statistical_anomalies = self._detect_statistical_anomalies(df, features)
            self.anomalies.extend(statistical_anomalies)
            
            # 3. Time series anomalies
            logger.info("  3. Time series anomaly detection...")
            timeseries_anomalies = self._detect_timeseries_anomalies(df)
            self.anomalies.extend(timeseries_anomalies)
            
            # 4. ML-based anomaly detection (if active)
            if self.use_advanced_models:
                try:
                    logger.info("  4. Machine learning anomaly detection...")
                    ml_anomalies = self._detect_ml_anomalies(df, features)
                    self.anomalies.extend(ml_anomalies)
                except Exception as e:
                    logger.warning(f"ML anomaly detection skipped: {e}")
            
            # 5. Add anomaly markers to data
            df = self._mark_anomalies_in_data(df)
            
            # 6. Calculate anomaly score
            df = self._calculate_anomaly_score(df)
            
            logger.info(f"Anomaly detection completed: {len(self.anomalies)} anomalies found")
            return df
            
        except Exception as e:
            logger.error(f"Error during anomaly detection: {e}")
            raise
    
    def _detect_threshold_anomalies(self, data: pd.DataFrame) -> List[Anomaly]:
        """Threshold-based anomaly detection."""
        anomalies = []
        
        for param, thresholds in self.TB2_THRESHOLDS.items():
            if param in data.columns:
                param_data = data[param].dropna()
                
                # Critical minimum below
                if 'critical_min' in thresholds:
                    critical_min_mask = param_data < thresholds['critical_min']
                    for idx in param_data[critical_min_mask].index:
                        anomaly = Anomaly(
                            timestamp=data.loc[idx, 'timestamp'] if 'timestamp' in data.columns else idx,
                            anomaly_type=AnomalyType.BATTERY_CRITICAL if param == 'battery_percent' 
                                      else AnomalyType.STATISTICAL_OUTLIER,
                            parameter=param,
                            value=float(param_data.loc[idx]),
                            threshold=(thresholds['critical_min'], thresholds.get('max')),
                            confidence=0.95,
                            severity="CRITICAL",
                            description=f"{param} BELOW CRITICAL LEVEL: {param_data.loc[idx]:.2f}",
                            recommendation="IMMEDIATE ACTION REQUIRED"
                        )
                        anomalies.append(anomaly)
                
                # Critical maximum above
                if 'critical_max' in thresholds:
                    critical_max_mask = param_data > thresholds['critical_max']
                    for idx in param_data[critical_max_mask].index:
                        anomaly_type = AnomalyType.MOTOR_OVERHEAT if param == 'motor_temp_c' \
                                     else AnomalyType.ALTITUDE_EXTREME if param == 'altitude_m' \
                                     else AnomalyType.SPEED_DANGEROUS if param == 'speed_mps' \
                                     else AnomalyType.STATISTICAL_OUTLIER
                        
                        anomaly = Anomaly(
                            timestamp=data.loc[idx, 'timestamp'] if 'timestamp' in data.columns else idx,
                            anomaly_type=anomaly_type,
                            parameter=param,
                            value=float(param_data.loc[idx]),
                            threshold=(thresholds.get('min'), thresholds['critical_max']),
                            confidence=0.95,
                            severity="CRITICAL",
                            description=f"{param} ABOVE CRITICAL LEVEL: {param_data.loc[idx]:.2f}",
                            recommendation="IMMEDIATE ACTION REQUIRED"
                        )
                        anomalies.append(anomaly)
                
                # Normal threshold violations
                min_mask = param_data < thresholds['min']
                max_mask = param_data > thresholds['max']
                
                for idx in param_data[min_mask | max_mask].index:
                    if idx not in [a.timestamp for a in anomalies]:  # If not already added as critical
                        anomaly = Anomaly(
                            timestamp=data.loc[idx, 'timestamp'] if 'timestamp' in data.columns else idx,
                            anomaly_type=AnomalyType.STATISTICAL_OUTLIER,
                            parameter=param,
                            value=float(param_data.loc[idx]),
                            threshold=(thresholds['min'], thresholds['max']),
                            confidence=0.85,
                            severity="HIGH",
                            description=f"{param} OUTSIDE NORMAL LIMITS: {param_data.loc[idx]:.2f}",
                            recommendation="CONTINUE MONITORING, INTERVENE IF NECESSARY"
                        )
                        anomalies.append(anomaly)
        
        return anomalies
    
    def _detect_statistical_anomalies(self, data: pd.DataFrame, 
                                    features: Optional[List[str]]) -> List[Anomaly]:
        """Statistical anomaly detection methods."""
        anomalies = []
        
        if features is None:
            features = data.select_dtypes(include=[np.number]).columns.tolist()
        
        for feature in features:
            if feature in data.columns:
                try:
                    # Z-Score method
                    mean = data[feature].mean()
                    std = data[feature].std()
                    
                    if std > 0:  # Prevent division by zero
                        z_scores = np.abs((data[feature] - mean) / std)
                        z_anomalies = data[z_scores > 3.0]  # 3 sigma rule
                        
                        for idx in z_anomalies.index:
                            anomaly = Anomaly(
                                timestamp=data.loc[idx, 'timestamp'] if 'timestamp' in data.columns else idx,
                                anomaly_type=AnomalyType.STATISTICAL_OUTLIER,
                                parameter=feature,
                                value=float(data.loc[idx, feature]),
                                confidence=min(0.9, float(z_scores.loc[idx] / 5.0)),
                                severity="MEDIUM",
                                description=f"{feature} STATISTICAL OUTLIER: "
                                          f"{data.loc[idx, feature]:.2f} (Z-Score: {z_scores.loc[idx]:.2f})",
                                recommendation="STATISTICAL ANALYSIS REQUIRED"
                            )
                            anomalies.append(anomaly)
                    
                    # IQR method (Interquartile Range)
                    Q1 = data[feature].quantile(0.25)
                    Q3 = data[feature].quantile(0.75)
                    IQR = Q3 - Q1
                    
                    if IQR > 0:
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        
                        iqr_anomalies = data[(data[feature] < lower_bound) | 
                                            (data[feature] > upper_bound)]
                        
                        for idx in iqr_anomalies.index:
                            # Add if not already found by z-score
                            if idx not in [a.timestamp for a in anomalies if a.parameter == feature]:
                                anomaly = Anomaly(
                                    timestamp=data.loc[idx, 'timestamp'] if 'timestamp' in data.columns else idx,
                                    anomaly_type=AnomalyType.STATISTICAL_OUTLIER,
                                    parameter=feature,
                                    value=float(data.loc[idx, feature]),
                                    confidence=0.8,
                                    severity="MEDIUM",
                                    description=f"{feature} IQR OUTLIER: "
                                              f"{data.loc[idx, feature]:.2f}",
                                    recommendation="DATA CLEANING MAY BE NEEDED"
                                )
                                anomalies.append(anomaly)
                                
                except Exception as e:
                    logger.warning(f"{feature} statistical analysis failed: {e}")
                    continue
        
        return anomalies
    
    def _detect_timeseries_anomalies(self, data: pd.DataFrame) -> List[Anomaly]:
        """Detect time series anomalies."""
        anomalies = []
        
        time_series_params = ['altitude_m', 'speed_mps', 'battery_percent', 
                            'motor_temp_c', 'pressure_hpa']
        
        for param in time_series_params:
            if param in data.columns:
                try:
                    values = data[param].values
                    
                    # Detect sudden changes (gradient-based)
                    if len(values) > 2:
                        gradients = np.gradient(values)
                        
                        # Standard deviation of gradient
                        grad_std = np.std(gradients)
                        if grad_std > 0:
                            grad_z_scores = np.abs(gradients / grad_std)
                            
                            # Sudden change points
                            sudden_changes = np.where(grad_z_scores > 2.5)[0]
                            
                            for idx in sudden_changes:
                                if idx < len(data):
                                    anomaly = Anomaly(
                                        timestamp=data.iloc[idx]['timestamp'] if 'timestamp' in data.columns else idx,
                                        anomaly_type=AnomalyType.PATTERN_ANOMALY,
                                        parameter=param,
                                        value=float(values[idx]),
                                        confidence=0.75,
                                        severity="LOW",
                                        description=f"{param} SUDDEN CHANGE: "
                                                  f"{values[idx]:.2f} (Gradient: {gradients[idx]:.2f})",
                                        recommendation="DEVIATION FROM NORMAL FLIGHT PROFILE"
                                    )
                                    anomalies.append(anomaly)
                    
                    # Straight line detection (possible sensor stuck)
                    if len(values) > 10:
                        # Standard deviation of last 10 values
                        rolling_std = pd.Series(values).rolling(window=10).std()
                        stuck_sensors = rolling_std[rolling_std < 0.01 * np.std(values)].index
                        
                        for idx in stuck_sensors:
                            if not pd.isna(idx) and idx < len(data):
                                anomaly = Anomaly(
                                    timestamp=data.iloc[int(idx)]['timestamp'] if 'timestamp' in data.columns else int(idx),
                                    anomaly_type=AnomalyType.PATTERN_ANOMALY,
                                    parameter=param,
                                    value=float(values[int(idx)]),
                                    confidence=0.7,
                                    severity="LOW",
                                    description=f"{param} SUSPECTED SENSOR STUCK",
                                    recommendation="SENSOR CALIBRATION REQUIRED"
                                )
                                anomalies.append(anomaly)
                                
                except Exception as e:
                    logger.warning(f"{param} time series analysis failed: {e}")
                    continue
        
        return anomalies
    
    def _detect_ml_anomalies(self, data: pd.DataFrame, 
                           features: Optional[List[str]]) -> List[Anomaly]:
        """Machine learning-based anomaly detection."""
        anomalies = []
        
        try:
            # Scikit-learn imports
            from sklearn.ensemble import IsolationForest
            from sklearn.preprocessing import StandardScaler
            
            if features is None:
                features = data.select_dtypes(include=[np.number]).columns.tolist()
                # Remove GPS coordinates
                features = [f for f in features if f not in ['latitude', 'longitude']]
            
            # Prepare features
            X = data[features].fillna(data[features].mean())
            
            # Scale
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Isolation Forest model
            iso_forest = IsolationForest(
                contamination=0.1,  # Expect 10% anomalies
                random_state=42,
                n_estimators=100
            )
            
            iso_forest.fit(X_scaled)
            predictions = iso_forest.predict(X_scaled)
            scores = iso_forest.decision_function(X_scaled)
            
            # Mark anomalies
            anomaly_indices = np.where(predictions == -1)[0]
            
            for idx in anomaly_indices:
                if idx < len(data):
                    # Which feature is most abnormal?
                    feature_contributions = np.abs(X_scaled[idx])
                    if len(feature_contributions) > 0:
                        top_feature_idx = np.argmax(feature_contributions)
                        top_feature = features[top_feature_idx]
                        
                        anomaly = Anomaly(
                            timestamp=data.iloc[idx]['timestamp'] if 'timestamp' in data.columns else idx,
                            anomaly_type=AnomalyType.STATISTICAL_OUTLIER,
                            parameter=top_feature,
                            value=float(data.iloc[idx][top_feature]),
                            confidence=min(0.95, float(1.0 - (scores[idx] + 0.5))),
                            severity="HIGH",
                            description=f"ML-BASED ANOMALY: {top_feature} "
                                      f"({data.iloc[idx][top_feature]:.2f})",
                            recommendation="MACHINE LEARNING MODEL DETECTED ANOMALY"
                        )
                        anomalies.append(anomaly)
            
            # Save model
            self.models['isolation_forest'] = iso_forest
            self.scalers['standard'] = scaler
            
        except ImportError as e:
            logger.error(f"Scikit-learn not installed: {e}")
            logger.info("Install with: pip install scikit-learn")
        except Exception as e:
            logger.error(f"ML anomaly detection failed: {e}")
        
        return anomalies
    
    def _mark_anomalies_in_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add anomaly markers to data."""
        df = data.copy()
        
        # Initialize anomaly columns
        df['is_anomaly'] = False
        df['anomaly_type'] = ''
        df['anomaly_confidence'] = 0.0
        df['anomaly_severity'] = ''
        
        # Mark each anomaly
        for anomaly in self.anomalies:
            if isinstance(anomaly.timestamp, (int, np.integer)):
                idx = anomaly.timestamp
            else:
                # Find index by timestamp
                if 'timestamp' in df.columns:
                    idx = df[df['timestamp'] == anomaly.timestamp].index
                    if len(idx) > 0:
                        idx = idx[0]
                    else:
                        continue
                else:
                    continue
            
            if idx < len(df):
                df.loc[idx, 'is_anomaly'] = True
                df.loc[idx, 'anomaly_type'] = anomaly.anomaly_type.value
                df.loc[idx, 'anomaly_confidence'] = anomaly.confidence
                df.loc[idx, 'anomaly_severity'] = anomaly.severity
        
        return df
    
    def _calculate_anomaly_score(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate overall anomaly score."""
        df = data.copy()
        
        if 'is_anomaly' not in df.columns:
            df['anomaly_score'] = 0.0
            return df
        
        # Weights by severity
        severity_weights = {
            'CRITICAL': 1.0,
            'HIGH': 0.7,
            'MEDIUM': 0.4,
            'LOW': 0.2
        }
        
        # Calculate anomaly score
        df['anomaly_score'] = 0.0
        
        for idx in df[df['is_anomaly']].index:
            severity = df.loc[idx, 'anomaly_severity']
            confidence = df.loc[idx, 'anomaly_confidence']
            
            weight = severity_weights.get(severity, 0.5)
            score = weight * confidence
            
            df.loc[idx, 'anomaly_score'] = min(1.0, score)
        
        # Anomaly density with rolling window
        if len(df) > 10:
            window_size = min(20, len(df) // 5)
            df['anomaly_density'] = df['is_anomaly'].rolling(
                window=window_size, center=True
            ).mean().fillna(0)
        
        return df
    
    def generate_anomaly_report(self) -> Dict[str, Any]:
        """Generate anomaly report."""
        if not self.anomalies:
            return {"message": "No anomalies detected"}
        
        report = {
            "summary": {
                "total_anomalies": len(self.anomalies),
                "detection_time": datetime.now().isoformat(),
                "methods_used": [
                    "Threshold-based",
                    "Statistical",
                    "Time-series",
                    "ML-based" if self.use_advanced_models else "ML-based (skipped)"
                ]
            },
            "severity_distribution": {},
            "parameter_distribution": {},
            "anomaly_types": {},
            "critical_anomalies": [],
            "recommendations": []
        }
        
        # Severity distribution
        severities = [a.severity for a in self.anomalies]
        for severity in set(severities):
            report["severity_distribution"][severity] = severities.count(severity)
        
        # Parameter distribution
        params = [a.parameter for a in self.anomalies]
        for param in set(params):
            report["parameter_distribution"][param] = params.count(param)
        
        # Anomaly types
        types = [a.anomaly_type.value for a in self.anomalies]
        for anomaly_type in set(types):
            report["anomaly_types"][anomaly_type] = types.count(anomaly_type)
        
        # Critical anomalies
        critical = [a for a in self.anomalies if a.severity == "CRITICAL"]
        report["critical_anomalies"] = [a.to_dict() for a in critical[:5]]  # First 5
        
        # Recommendations
        unique_recommendations = list(set([a.recommendation for a in self.anomalies]))
        report["recommendations"] = unique_recommendations[:10]  # First 10
        
        return report
    
    def print_detailed_report(self):
        """Print detailed anomaly report to terminal."""
        if not self.anomalies:
            print("\n✅ NO ANOMALIES DETECTED")
            return
        
        print("\n" + "="*80)
        print("🤖 AI ANOMALY DETECTION REPORT - DETAILED")
        print("="*80)
        
        print(f"\n📊 SUMMARY:")
        print(f"   Total Anomalies: {len(self.anomalies)}")
        print(f"   Detection Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Severity distribution
        print(f"\n⚠️  SEVERITY DISTRIBUTION:")
        severities = [a.severity for a in self.anomalies]
        for severity in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']:
            count = severities.count(severity)
            if count > 0:
                print(f"   {severity}: {count}")
        
        # Parameter distribution
        print(f"\n📈 PARAMETER DISTRIBUTION:")
        params = [a.parameter for a in self.anomalies]
        param_counts = {p: params.count(p) for p in set(params)}
        for param, count in sorted(param_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"   {param}: {count}")
        
        # Critical anomalies
        critical = [a for a in self.anomalies if a.severity == "CRITICAL"]
        if critical:
            print(f"\n🚨 CRITICAL ANOMALIES (First 3):")
            for i, anomaly in enumerate(critical[:3], 1):
                print(f"\n   {i}. {anomaly.parameter.upper()}:")
                print(f"      Value: {anomaly.value:.2f}")
                print(f"      Type: {anomaly.anomaly_type.value}")
                print(f"      Confidence: {anomaly.confidence:.1%}")
                print(f"      Description: {anomaly.description}")
                print(f"      Recommendation: {anomaly.recommendation}")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        recommendations = list(set([a.recommendation for a in self.anomalies]))
        for i, rec in enumerate(recommendations[:5], 1):
            print(f"   {i}. {rec}")
        
        print("\n" + "="*80)


def test_anomaly_detector():
    """Test the anomaly detector."""
    print("🧪 AI Anomaly Detector Test Starting...")
    print("=" * 50)
    
    try:
        # First create test data with simulator
        from simulator import DroneTelemetrySimulator
        
        print("1. Creating test data...")
        sim = DroneTelemetrySimulator(flight_duration=120, sampling_rate=1)
        test_data = sim.generate_normal_flight()
        test_data = sim.inject_anomalies(test_data, 
                                        ['battery_drop', 'motor_overheat', 
                                         'altitude_spike', 'vibration_high'])
        
        print(f"   ✅ Test data ready: {len(test_data)} samples")
        
        # Initialize anomaly detector
        print("\n2. Initializing AI Anomaly Detector...")
        detector = AIAnomalyDetector(use_advanced_models=True)
        
        # Detect all anomalies
        print("\n3. Running anomaly detection...")
        features = ['altitude_m', 'speed_mps', 'battery_percent', 
                   'motor_temp_c', 'vibration', 'pressure_hpa']
        
        result_data = detector.detect_all_anomalies(test_data, features)
        
        print(f"   ✅ Anomaly detection completed:")
        
        # Anomaly statistics
        if 'is_anomaly' in result_data.columns:
            anomaly_count = result_data['is_anomaly'].sum()
            print(f"      - Anomalies detected: {anomaly_count}")
            
            if anomaly_count > 0:
                severity_counts = result_data['anomaly_severity'].value_counts()
                print(f"      - Severity distribution:")
                for severity, count in severity_counts.items():
                    if pd.notna(severity):
                        print(f"        {severity}: {count}")
        
        # Detailed report
        print("\n4. Generating detailed report...")
        detector.print_detailed_report()
        
        # Save report
        print("\n5. Saving report...")
        report = detector.generate_anomaly_report()
        
        # Save to CSV
        import os
        os.makedirs('outputs', exist_ok=True)
        
        # Save data with anomalies
        result_data.to_csv('outputs/anomaly_detection_results.csv', index=False)
        print("   💾 Data with anomalies saved: outputs/anomaly_detection_results.csv")
        
        # Save report as JSON
        import json
        with open('outputs/anomaly_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("   💾 Report saved: outputs/anomaly_report.json")
        
        print("\n🎉 AI Anomaly Detector test completed successfully!")
        
    except ImportError as e:
        print(f"❌ Required packages not installed: {e}")
        print("   📌 Run these commands:")
        print("      pip install scikit-learn")
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run anomaly detector test when executed directly
    test_anomaly_detector()