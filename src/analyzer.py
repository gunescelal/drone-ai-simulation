"""
Drone Telemetry Analyzer
Analyzes flight data, extracts statistics, and generates reports.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass
from enum import Enum

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SeverityLevel(Enum):
    """Anomaly severity levels."""
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


@dataclass
class Threshold:
    """Threshold definition."""
    parameter: str
    min_value: float
    max_value: float
    warning_min: Optional[float] = None
    warning_max: Optional[float] = None
    unit: str = ""
    description: str = ""

    def __post_init__(self):
        """Automatically set warning thresholds."""
        if self.warning_min is None:
            self.warning_min = self.min_value * 1.1 if self.min_value > 0 else self.min_value * 0.9
        if self.warning_max is None:
            self.warning_max = self.max_value * 0.9 if self.max_value > 0 else self.max_value * 1.1


class DroneTelemetryAnalyzer:
    """
    Analyzes drone telemetry data.
    
    Optimized for Baykar TB2-like UAVs.
    """
    
    # Thresholds for Baykar TB2
    TB2_THRESHOLDS = [
        Threshold(
            parameter="altitude_m",
            min_value=0,
            max_value=8200,
            warning_min=50,
            warning_max=8000,
            unit="meters",
            description="Flight altitude"
        ),
        Threshold(
            parameter="speed_mps",
            min_value=0,
            max_value=70,
            warning_min=5,
            warning_max=65,
            unit="m/s",
            description="Ground speed"
        ),
        Threshold(
            parameter="battery_percent",
            min_value=15,
            max_value=100,
            warning_min=25,
            warning_max=95,
            unit="%",
            description="Battery level"
        ),
        Threshold(
            parameter="motor_temp_c",
            min_value=20,
            max_value=85,
            warning_min=30,
            warning_max=75,
            unit="°C",
            description="Motor temperature"
        ),
        Threshold(
            parameter="vibration",
            min_value=0,
            max_value=4.0,
            warning_min=0.1,
            warning_max=3.0,
            unit="units",
            description="Vibration level"
        ),
        Threshold(
            parameter="pressure_hpa",
            min_value=200,
            max_value=1100,
            warning_min=300,
            warning_max=1050,
            unit="hPa",
            description="Air pressure"
        ),
        Threshold(
            parameter="vertical_speed_mps",
            min_value=-15,
            max_value=15,
            warning_min=-10,
            warning_max=10,
            unit="m/s",
            description="Vertical speed"
        ),
    ]
    
    def __init__(self, telemetry_data: pd.DataFrame):
        """
        Initialize analyzer.
        
        Args:
            telemetry_data: Telemetry data to analyze
        """
        self.data = telemetry_data.copy()
        self.analysis_results: Dict[str, Any] = {}
        self.anomalies: List[Dict] = []
        
        logger.info(f"Analyzer initialized: {len(self.data)} samples")
    
    def run_complete_analysis(self) -> Dict[str, Any]:
        """
        Run all analyses and return results.
        
        Returns:
            Dict[str, Any]: All analysis results
        """
        logger.info("Running complete analysis...")
        
        try:
            # 1. Basic statistics
            self.analysis_results['basic_stats'] = self.calculate_basic_statistics()
            
            # 2. Flight summary
            self.analysis_results['flight_summary'] = self.calculate_flight_summary()
            
            # 3. Threshold checks
            self.analysis_results['threshold_checks'] = self.check_all_thresholds()
            
            # 4. Trend analyses
            self.analysis_results['trend_analysis'] = self.analyze_trends()
            
            # 5. Correlation analysis
            self.analysis_results['correlations'] = self.calculate_correlations()
            
            # 6. Detect anomalies
            self.analysis_results['detected_anomalies'] = self.detect_threshold_anomalies()
            
            logger.info("Complete analysis finished")
            return self.analysis_results
            
        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            raise
    
    def calculate_basic_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Calculate basic statistics for each parameter.
        
        Returns:
            Dict[str, Dict[str, float]]: Statistics per parameter
        """
        logger.info("Calculating basic statistics...")
        
        stats = {}
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            try:
                column_data = self.data[column].dropna()
                
                if len(column_data) > 0:
                    stats[column] = {
                        'count': int(len(column_data)),
                        'mean': float(column_data.mean()),
                        'std': float(column_data.std()),
                        'min': float(column_data.min()),
                        '25%': float(column_data.quantile(0.25)),
                        'median': float(column_data.median()),
                        '75%': float(column_data.quantile(0.75)),
                        'max': float(column_data.max()),
                        'range': float(column_data.max() - column_data.min()),
                        'variance': float(column_data.var()),
                    }
            except Exception as e:
                logger.warning(f"Could not calculate statistics for {column}: {e}")
                continue
        
        logger.info(f"Statistics calculated for {len(stats)} parameters")
        return stats
    
    def calculate_flight_summary(self) -> Dict[str, Any]:
        """
        Calculate overall flight summary.
        
        Returns:
            Dict[str, Any]: Flight summary
        """
        logger.info("Calculating flight summary...")
        
        summary = {}
        
        try:
            # Flight duration
            if 'timestamp' in self.data.columns:
                time_diff = (self.data['timestamp'].iloc[-1] - 
                           self.data['timestamp'].iloc[0])
                summary['flight_duration_seconds'] = time_diff.total_seconds()
                summary['flight_duration_minutes'] = time_diff.total_seconds() / 60
                summary['start_time'] = self.data['timestamp'].iloc[0].isoformat()
                summary['end_time'] = self.data['timestamp'].iloc[-1].isoformat()
            
            # Altitude summary
            if 'altitude_m' in self.data.columns:
                summary['max_altitude'] = float(self.data['altitude_m'].max())
                summary['min_altitude'] = float(self.data['altitude_m'].min())
                summary['avg_altitude'] = float(self.data['altitude_m'].mean())
            
            # Speed summary
            if 'speed_mps' in self.data.columns:
                summary['max_speed'] = float(self.data['speed_mps'].max())
                summary['avg_speed'] = float(self.data['speed_mps'].mean())
            
            # Battery consumption
            if 'battery_percent' in self.data.columns:
                battery_start = self.data['battery_percent'].iloc[0]
                battery_end = self.data['battery_percent'].iloc[-1]
                summary['battery_consumption'] = float(battery_start - battery_end)
                summary['battery_start'] = float(battery_start)
                summary['battery_end'] = float(battery_end)
                summary['battery_consumption_rate'] = float(
                    summary['battery_consumption'] / summary['flight_duration_seconds'] * 60
                ) if 'flight_duration_seconds' in summary else 0
            
            # Distance estimation (simple)
            if 'speed_mps' in self.data.columns and 'flight_duration_seconds' in summary:
                # Average speed × duration
                estimated_distance = summary['avg_speed'] * summary['flight_duration_seconds']
                summary['estimated_distance_m'] = float(estimated_distance)
                summary['estimated_distance_km'] = float(estimated_distance / 1000)
            
            # Total sample count
            summary['total_samples'] = len(self.data)
            
            # Missing data check
            missing_data = self.data.isnull().sum()
            summary['missing_data_counts'] = missing_data[missing_data > 0].to_dict()
            summary['total_missing_values'] = int(missing_data.sum())
            
            logger.info("Flight summary calculated")
            return summary
            
        except Exception as e:
            logger.error(f"Error calculating flight summary: {e}")
            return {}
    
    def check_all_thresholds(self) -> Dict[str, Dict[str, Any]]:
        """
        Check all threshold values.
        
        Returns:
            Dict[str, Dict[str, Any]]: Threshold violation results
        """
        logger.info("Checking threshold values...")
        
        violations = {}
        
        for threshold in self.TB2_THRESHOLDS:
            if threshold.parameter in self.data.columns:
                param_violations = self._check_single_threshold(threshold)
                
                if param_violations['total_violations'] > 0:
                    violations[threshold.parameter] = param_violations
        
        logger.info(f"Threshold checks completed: "
                   f"{len(violations)} parameters with violations detected")
        return violations
    
    def _check_single_threshold(self, threshold: Threshold) -> Dict[str, Any]:
        """Check threshold for a single parameter."""
        data_series = self.data[threshold.parameter].dropna()
        
        # Critical violations (outside min/max)
        critical_min = data_series[data_series < threshold.min_value]
        critical_max = data_series[data_series > threshold.max_value]
        
        # Warning violations (outside warning thresholds)
        warning_min = data_series[
            (data_series < threshold.warning_min) & 
            (data_series >= threshold.min_value)
        ] if threshold.warning_min is not None else pd.Series(dtype=float)
        
        warning_max = data_series[
            (data_series > threshold.warning_max) & 
            (data_series <= threshold.max_value)
        ] if threshold.warning_max is not None else pd.Series(dtype=float)
        
        # Find indices of violation samples
        critical_indices = list(critical_min.index) + list(critical_max.index)
        warning_indices = list(warning_min.index) + list(warning_max.index)
        
        return {
            'parameter': threshold.parameter,
            'unit': threshold.unit,
            'description': threshold.description,
            'threshold_min': threshold.min_value,
            'threshold_max': threshold.max_value,
            'warning_min': threshold.warning_min,
            'warning_max': threshold.warning_max,
            'critical_violations': len(critical_min) + len(critical_max),
            'warning_violations': len(warning_min) + len(warning_max),
            'total_violations': len(critical_min) + len(critical_max) + 
                              len(warning_min) + len(warning_max),
            'critical_indices': critical_indices,
            'warning_indices': warning_indices,
            'current_min': float(data_series.min()),
            'current_max': float(data_series.max()),
            'current_mean': float(data_series.mean()),
        }
    
    def analyze_trends(self) -> Dict[str, Any]:
        """
        Analyze time series trends.
        
        Returns:
            Dict[str, Any]: Trend analysis results
        """
        logger.info("Analyzing trends...")
        
        trends = {}
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            if column in ['latitude', 'longitude']:  # GPS coordinates not suitable for trend analysis
                continue
                
            try:
                data_series = self.data[column].dropna()
                
                if len(data_series) > 1:
                    # Linear regression for trend
                    x = np.arange(len(data_series))
                    y = data_series.values
                    
                    # Simple linear regression
                    coeff = np.polyfit(x, y, 1)
                    slope = coeff[0]  # Slope (trend)
                    
                    # Trend direction
                    if slope > 0.01:
                        trend_direction = "INCREASING ↗"
                    elif slope < -0.01:
                        trend_direction = "DECREASING ↘"
                    else:
                        trend_direction = "STABLE →"
                    
                    # Change rate
                    if len(data_series) >= 2:
                        total_change = data_series.iloc[-1] - data_series.iloc[0]
                        percent_change = (total_change / data_series.iloc[0] * 100) if data_series.iloc[0] != 0 else 0
                    else:
                        total_change = percent_change = 0
                    
                    trends[column] = {
                        'trend_slope': float(slope),
                        'trend_direction': trend_direction,
                        'total_change': float(total_change),
                        'percent_change': float(percent_change),
                        'start_value': float(data_series.iloc[0]),
                        'end_value': float(data_series.iloc[-1]),
                        'volatility': float(data_series.std() / data_series.mean()) if data_series.mean() != 0 else 0,
                    }
                    
            except Exception as e:
                logger.warning(f"Could not analyze trend for {column}: {e}")
                continue
        
        logger.info(f"Trend analysis completed for {len(trends)} parameters")
        return trends
    
    def calculate_correlations(self) -> pd.DataFrame:
        """
        Calculate correlations between parameters.
        
        Returns:
            pd.DataFrame: Correlation matrix
        """
        logger.info("Performing correlation analysis...")
        
        try:
            # Take only numeric columns
            numeric_data = self.data.select_dtypes(include=[np.number])
            
            if len(numeric_data.columns) < 2:
                logger.warning("Not enough numeric data for correlation")
                return pd.DataFrame()
            
            # Calculate correlation matrix
            correlation_matrix = numeric_data.corr()
            
            logger.info(f"Correlation analysis completed: "
                       f"{len(correlation_matrix)}×{len(correlation_matrix)} matrix")
            return correlation_matrix
            
        except Exception as e:
            logger.error(f"Error during correlation analysis: {e}")
            return pd.DataFrame()
    
    def detect_threshold_anomalies(self) -> List[Dict[str, Any]]:
        """
        Detect anomalies based on threshold violations.
        
        Returns:
            List[Dict[str, Any]]: Detected anomalies
        """
        logger.info("Detecting threshold-based anomalies...")
        
        anomalies = []
        threshold_checks = self.check_all_thresholds()
        
        for param, checks in threshold_checks.items():
            if checks['critical_violations'] > 0:
                # Critical violations
                for idx in checks['critical_indices']:
                    anomaly = {
                        'timestamp': self.data.loc[idx, 'timestamp'] if 'timestamp' in self.data.columns else idx,
                        'parameter': param,
                        'value': float(self.data.loc[idx, param]),
                        'threshold_min': checks['threshold_min'],
                        'threshold_max': checks['threshold_max'],
                        'severity': SeverityLevel.CRITICAL.value,
                        'type': 'THRESHOLD_VIOLATION',
                        'description': f"{param} critical threshold violation: {self.data.loc[idx, param]:.2f}{checks['unit']}",
                        'recommendation': 'IMMEDIATE ACTION REQUIRED'
                    }
                    anomalies.append(anomaly)
            
            if checks['warning_violations'] > 0:
                # Warning violations
                for idx in checks['warning_indices'][:5]:  # Show first 5 warnings
                    anomaly = {
                        'timestamp': self.data.loc[idx, 'timestamp'] if 'timestamp' in self.data.columns else idx,
                        'parameter': param,
                        'value': float(self.data.loc[idx, param]),
                        'threshold_min': checks['warning_min'],
                        'threshold_max': checks['warning_max'],
                        'severity': SeverityLevel.WARNING.value,
                        'type': 'WARNING_THRESHOLD',
                        'description': f"{param} warning threshold violation: {self.data.loc[idx, param]:.2f}{checks['unit']}",
                        'recommendation': 'CONTINUE MONITORING'
                    }
                    anomalies.append(anomaly)
        
        logger.info(f"{len(anomalies)} anomalies detected")
        return anomalies
    
    def generate_report(self, output_format: str = 'text') -> str:
        """
        Generate analysis report.
        
        Args:
            output_format: 'text' or 'markdown'
        
        Returns:
            str: Generated report
        """
        logger.info(f"Generating {output_format.upper()} report...")
        
        if not self.analysis_results:
            self.run_complete_analysis()
        
        if output_format.lower() == 'markdown':
            return self._generate_markdown_report()
        else:
            return self._generate_text_report()
    
    def _generate_text_report(self) -> str:
        """Generate report in text format."""
        report_lines = []
        
        # Header
        report_lines.append("=" * 70)
        report_lines.append("DRONE TELEMETRY ANALYSIS REPORT")
        report_lines.append("=" * 70)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Samples: {len(self.data)}")
        report_lines.append("")
        
        # 1. Flight Summary
        report_lines.append("1. FLIGHT SUMMARY")
        report_lines.append("-" * 40)
        if 'flight_summary' in self.analysis_results:
            summary = self.analysis_results['flight_summary']
            for key, value in summary.items():
                if key not in ['missing_data_counts', 'total_missing_values']:
                    report_lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        # 2. Anomaly Summary
        report_lines.append("\n2. ANOMALY SUMMARY")
        report_lines.append("-" * 40)
        if 'detected_anomalies' in self.analysis_results:
            anomalies = self.analysis_results['detected_anomalies']
            if anomalies:
                report_lines.append(f"  Total Anomalies Detected: {len(anomalies)}")
                
                # Group by severity
                severity_counts = {}
                for anomaly in anomalies:
                    sev = anomaly['severity']
                    severity_counts[sev] = severity_counts.get(sev, 0) + 1
                
                for severity, count in severity_counts.items():
                    report_lines.append(f"    {severity}: {count} anomalies")
                
                # Show first 5 critical anomalies
                critical_anomalies = [a for a in anomalies if a['severity'] == SeverityLevel.CRITICAL.value]
                if critical_anomalies:
                    report_lines.append("\n  Critical Anomalies (First 5):")
                    for i, anomaly in enumerate(critical_anomalies[:5], 1):
                        report_lines.append(f"    {i}. {anomaly['description']}")
            else:
                report_lines.append("  ✅ No anomalies detected")
        
        # 3. Threshold Violations
        report_lines.append("\n3. THRESHOLD VIOLATIONS")
        report_lines.append("-" * 40)
        if 'threshold_checks' in self.analysis_results:
            violations = self.analysis_results['threshold_checks']
            if violations:
                for param, checks in violations.items():
                    report_lines.append(f"\n  {param}:")
                    report_lines.append(f"    Critical: {checks['critical_violations']}")
                    report_lines.append(f"    Warning: {checks['warning_violations']}")
                    report_lines.append(f"    Current Range: {checks['current_min']:.2f} - {checks['current_max']:.2f}")
            else:
                report_lines.append("  ✅ All parameters within normal thresholds")
        
        # 4. Significant Trends
        report_lines.append("\n4. SIGNIFICANT TRENDS")
        report_lines.append("-" * 40)
        if 'trend_analysis' in self.analysis_results:
            trends = self.analysis_results['trend_analysis']
            significant_trends = {k: v for k, v in trends.items() 
                                if abs(v['percent_change']) > 5 or abs(v['trend_slope']) > 0.1}
            
            if significant_trends:
                for param, trend in significant_trends.items():
                    report_lines.append(f"  {param}: {trend['trend_direction']} "
                                      f"({trend['percent_change']:.1f}% change)")
            else:
                report_lines.append("  ✅ All parameters stable")
        
        report_lines.append("\n" + "=" * 70)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 70)
        
        return "\n".join(report_lines)
    
    def _generate_markdown_report(self) -> str:
        """Generate report in markdown format."""
        # Simple markdown report
        report = [
            "# Drone Telemetry Analysis Report",
            f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            f"*Total Samples: {len(self.data)}*",
            "",
            "## Summary",
            "Detailed analysis report in markdown format...",
            "",
            "## Anomalies Detected",
            "| Timestamp | Parameter | Value | Severity | Description |",
            "|-----------|-----------|-------|----------|-------------|",
        ]
        
        if 'detected_anomalies' in self.analysis_results:
            for anomaly in self.analysis_results['detected_anomalies'][:10]:  # First 10
                timestamp = anomaly.get('timestamp', 'N/A')
                if hasattr(timestamp, 'strftime'):
                    timestamp = timestamp.strftime('%H:%M:%S')
                
                report.append(
                    f"| {timestamp} | {anomaly['parameter']} | "
                    f"{anomaly['value']:.2f} | {anomaly['severity']} | "
                    f"{anomaly['description'][:50]}... |"
                )
        
        return "\n".join(report)
    
    def print_report(self):
        """Print analysis report to terminal."""
        print("\n" + "=" * 70)
        print("DRONE TELEMETRY ANALYSIS REPORT - TERMINAL OUTPUT")
        print("=" * 70)
        
        # Show short summary
        if 'flight_summary' in self.analysis_results:
            summary = self.analysis_results['flight_summary']
            print(f"\n📊 Flight Summary:")
            print(f"   Duration: {summary.get('flight_duration_minutes', 0):.1f} minutes")
            print(f"   Maximum Altitude: {summary.get('max_altitude', 0):.0f} m")
            print(f"   Average Speed: {summary.get('avg_speed', 0):.1f} m/s")
            print(f"   Battery Consumption: {summary.get('battery_consumption', 0):.1f}%")
        
        # Show anomalies
        if 'detected_anomalies' in self.analysis_results:
            anomalies = self.analysis_results['detected_anomalies']
            print(f"\n⚠️  Detected Anomalies: {len(anomalies)}")
            
            # Show critical anomalies
            critical = [a for a in anomalies if a['severity'] == SeverityLevel.CRITICAL.value]
            if critical:
                print(f"   🔴 CRITICAL: {len(critical)}")
                for anomaly in critical[:3]:  # First 3 critical
                    print(f"      • {anomaly['description']}")
            
            # Show warnings
            warnings = [a for a in anomalies if a['severity'] == SeverityLevel.WARNING.value]
            if warnings:
                print(f"   🟡 WARNING: {len(warnings)}")
        
        # Show threshold violations
        if 'threshold_checks' in self.analysis_results:
            violations = self.analysis_results['threshold_checks']
            if violations:
                print(f"\n🚨 Threshold Violations: {len(violations)} parameters")
                for param, checks in list(violations.items())[:3]:  # First 3
                    print(f"   {param}: {checks['critical_violations']} critical, "
                          f"{checks['warning_violations']} warning")
        
        print("\n" + "=" * 70)


def test_analyzer():
    """Test the analyzer."""
    print("🧪 Starting Analyzer Test...")
    print("=" * 50)
    
    try:
        # First create test data with simulator
        from simulator import DroneTelemetrySimulator
        
        print("1. Creating test data...")
        sim = DroneTelemetrySimulator(flight_duration=30, sampling_rate=1)
        test_data = sim.generate_normal_flight()
        test_data = sim.inject_anomalies(test_data, ['battery_drop', 'motor_overheat'])
        
        print(f"   ✅ Test data ready: {len(test_data)} samples")
        
        # Initialize analyzer
        print("\n2. Initializing analyzer...")
        analyzer = DroneTelemetryAnalyzer(test_data)
        
        # Run complete analysis
        print("\n3. Running complete analysis...")
        results = analyzer.run_complete_analysis()
        
        print(f"   ✅ Analysis completed:")
        print(f"      - Statistics: {len(results.get('basic_stats', {}))} parameters")
        print(f"      - Anomalies: {len(results.get('detected_anomalies', []))}")
        print(f"      - Threshold violations: {len(results.get('threshold_checks', {}))} parameters")
        
        # Print report
        print("\n4. Analysis report:")
        analyzer.print_report()
        
        # Generate detailed report
        print("\n5. Detailed report (first 20 lines):")
        detailed_report = analyzer.generate_report('text')
        print("\n".join(detailed_report.split('\n')[:20]))
        
        print("\n🎉 Analyzer test completed successfully!")
        
    except ImportError as e:
        print(f"❌ Simulator not found: {e}")
        print("   📌 Make sure to run simulator first")
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run analyzer test when executed directly
    test_analyzer()