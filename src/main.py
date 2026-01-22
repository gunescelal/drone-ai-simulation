"""
Drone Flight Simulation + AI Anomaly Detection - MAIN APPLICATION
Main application: Combines all modules and provides user interface.
"""

import argparse
import sys
from datetime import datetime
import logging

# Simple logging setup (no folder issues)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def main():
    """Main application."""
    print("\n" + "="*70)
    print("🚁 DRONE FLIGHT SIMULATION + AI ANOMALY DETECTION")
    print("="*70)
    print("🎯 Baykar TB2-like UAV Simulation and Anomaly Detection")
    print("="*70)
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='Drone Simulation and AI Anomaly Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage Examples:
  python src/main.py                         # Run with default settings
  python src/main.py --duration 300          # 5-minute flight
  python src/main.py --visualize             # With 3D visualization
  python src/main.py --all --duration 180    # All features with 3 minutes
  python src/main.py --help                  # Show help
        """
    )
    
    parser.add_argument('--duration', type=int, default=120,
                       help='Flight duration (seconds) [default: 120]')
    parser.add_argument('--sampling', type=float, default=1.0,
                       help='Sampling interval (seconds) [default: 1.0]')
    parser.add_argument('--visualize', action='store_true',
                       help='Create 3D visualization')
    parser.add_argument('--analyze', action='store_true',
                       help='Perform detailed data analysis')
    parser.add_argument('--detect', action='store_true',
                       help='Perform AI anomaly detection')
    parser.add_argument('--all', action='store_true',
                       help='Run all features (sim+analyze+detect+visualize)')
    parser.add_argument('--output', type=str, default='results',
                       help='Output folder name [default: results]')
    
    args = parser.parse_args()
    
    # '--all' flag activates other flags
    if args.all:
        args.visualize = True
        args.analyze = True
        args.detect = True
    
    # If no flag given, run all by default
    if not any([args.visualize, args.analyze, args.detect, args.all]):
        args.visualize = True
        args.analyze = True
        args.detect = True
    
    # Create output folder
    import os
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{args.output}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Application started: {timestamp}")
    logger.info(f"Parameters: {args.duration}s flight, {args.sampling}s sampling")
    logger.info(f"Output directory: {output_dir}")
    
    try:
        # 1. SIMULATION
        print(f"\n1️⃣  DRONE SIMULATION ({args.duration}s flight)...")
        from simulator import DroneTelemetrySimulator
        
        sim = DroneTelemetrySimulator(
            flight_duration=args.duration,
            sampling_rate=args.sampling
        )
        
        # Normal flight data
        print("   🛫 Generating normal flight data...")
        normal_data = sim.generate_normal_flight()
        
        # Add anomalies
        print("   ⚠️  Adding test anomalies...")
        anomaly_types = ['battery_drop', 'motor_overheat', 'altitude_spike', 'vibration_high']
        data_with_anomalies = sim.inject_anomalies(normal_data, anomaly_types)
        
        # Save to CSV
        csv_filename = f"drone_telemetry_{timestamp}.csv"
        csv_path = os.path.join(output_dir, csv_filename)
        data_with_anomalies.to_csv(csv_path, index=False)
        
        print(f"   ✅ Simulation completed: {len(data_with_anomalies)} samples")
        print(f"   💾 Data saved: {csv_path}")
        
        results = {
            'simulation': {'data': data_with_anomalies, 'file': csv_path},
            'analysis': None,
            'detection': None,
            'visualization': None
        }
        
        # 2. ANALYSIS (if requested)
        if args.analyze:
            print(f"\n2️⃣  DATA ANALYSIS...")
            try:
                from analyzer import DroneTelemetryAnalyzer
                
                analyzer = DroneTelemetryAnalyzer(data_with_anomalies)
                analysis_results = analyzer.run_complete_analysis()
                
                # Save analysis report
                report_filename = f"analysis_report_{timestamp}.txt"
                report_path = os.path.join(output_dir, report_filename)
                
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(analyzer.generate_report('text'))
                
                # Show short summary to console
                analyzer.print_report()
                
                print(f"   ✅ Analysis completed")
                print(f"   📄 Report saved: {report_path}")
                
                results['analysis'] = {
                    'results': analysis_results,
                    'report': report_path
                }
                
            except Exception as e:
                print(f"   ❌ Analysis error: {e}")
                logger.error(f"Analysis error: {e}")
        
        # 3. AI ANOMALY DETECTION (if requested)
        if args.detect:
            print(f"\n3️⃣  AI ANOMALY DETECTION...")
            try:
                from anomaly_detector import AIAnomalyDetector
                
                detector = AIAnomalyDetector(use_advanced_models=True)
                
                # Define features
                features = ['altitude_m', 'speed_mps', 'battery_percent', 
                           'motor_temp_c', 'vibration', 'pressure_hpa']
                
                # Detect anomalies
                anomaly_data = detector.detect_all_anomalies(data_with_anomalies, features)
                
                # Save data with anomalies
                anomaly_filename = f"anomaly_detected_{timestamp}.csv"
                anomaly_path = os.path.join(output_dir, anomaly_filename)
                anomaly_data.to_csv(anomaly_path, index=False)
                
                # Show report
                detector.print_detailed_report()
                
                # Save simple JSON report (no timestamp issues)
                import json
                simple_report = {
                    'timestamp': timestamp,
                    'total_samples': len(anomaly_data),
                    'anomalies_detected': int(anomaly_data['is_anomaly'].sum()),
                    'critical_count': len([a for a in detector.anomalies if a.severity == "CRITICAL"]),
                    'features_used': features,
                    'output_file': anomaly_path
                }
                
                report_filename = f"anomaly_report_{timestamp}.json"
                report_path = os.path.join(output_dir, report_filename)
                
                with open(report_path, 'w', encoding='utf-8') as f:
                    json.dump(simple_report, f, indent=2, ensure_ascii=False)
                
                print(f"   ✅ AI anomaly detection completed")
                print(f"   📊 {anomaly_data['is_anomaly'].sum()} anomalies detected")
                print(f"   💾 Results saved: {anomaly_path}")
                print(f"   📄 Report saved: {report_path}")
                
                results['detection'] = {
                    'data': anomaly_data,
                    'file': anomaly_path,
                    'report': report_path,
                    'anomaly_count': int(anomaly_data['is_anomaly'].sum())
                }
                
            except Exception as e:
                print(f"   ❌ Anomaly detection error: {e}")
                logger.error(f"Anomaly detection error: {e}")
        
        # 4. 3D VISUALIZATION (if requested)
        if args.visualize:
            print(f"\n4️⃣  3D VISUALIZATION...")
            try:
                from visualizer_3d import Drone3DVisualizer
                
                # Which data to use?
                viz_data = results['detection']['data'] if results['detection'] else data_with_anomalies
                
                visualizer = Drone3DVisualizer(viz_data)
                
                # Create all visualizations
                print("   🎨 Creating 3D visualizations...")
                
                # 3D flight path
                fig_3d = visualizer.create_3d_flight_path()
                html_3d = os.path.join(output_dir, f"3d_flight_path_{timestamp}.html")
                fig_3d.write_html(html_3d)
                
                # Dashboard
                fig_dash = visualizer.create_dashboard()
                html_dash = os.path.join(output_dir, f"dashboard_{timestamp}.html")
                fig_dash.write_html(html_dash)
                
                # Drone model
                fig_model = visualizer.create_realistic_drone_model()
                html_model = os.path.join(output_dir, f"drone_model_{timestamp}.html")
                fig_model.write_html(html_model)
                
                print(f"   ✅ 3D visualizations created")
                print(f"   🌐 3D Flight Path: file://{os.path.abspath(html_3d)}")
                print(f"   📊 Dashboard: file://{os.path.abspath(html_dash)}")
                print(f"   🤖 Drone Model: file://{os.path.abspath(html_model)}")
                
                results['visualization'] = {
                    '3d_flight_path': html_3d,
                    'dashboard': html_dash,
                    'drone_model': html_model
                }
                
            except Exception as e:
                print(f"   ❌ Visualization error: {e}")
                logger.error(f"Visualization error: {e}")
        
        # 5. RESULT SUMMARY
        print(f"\n" + "="*70)
        print("🎉 PROJECT COMPLETED!")
        print("="*70)
        
        print(f"\n📋 RESULT SUMMARY:")
        print(f"   📅 Time: {timestamp}")
        print(f"   ⏱️  Flight Duration: {args.duration} seconds")
        print(f"   📊 Total Samples: {len(data_with_anomalies)}")
        
        if results['analysis']:
            print(f"   📈 Analysis: COMPLETED ✓")
        
        if results['detection']:
            anomaly_count = results['detection']['anomaly_count']
            print(f"   🤖 AI Detection: {anomaly_count} anomalies found ✓")
        
        if results['visualization']:
            print(f"   🎨 3D Visualization: 3 HTML files created ✓")
        
        print(f"\n📁 OUTPUTS ({output_dir}/):")
        print(f"   📄 Telemetry Data: {csv_filename}")
        
        if results['analysis'] and results['analysis']['report']:
            print(f"   📊 Analysis Report: analysis_report_{timestamp}.txt")
        
        if results['detection']:
            print(f"   🔍 Data with Anomalies: anomaly_detected_{timestamp}.csv")
            print(f"   📋 Anomaly Report: anomaly_report_{timestamp}.json")
        
        if results['visualization']:
            print(f"   🌐 3D Flight Path: 3d_flight_path_{timestamp}.html")
            print(f"   📈 Dashboard: dashboard_{timestamp}.html")
            print(f"   🤖 Drone Model: drone_model_{timestamp}.html")
        
        print(f"\n🎮 TO OPEN IN BROWSER (click or copy link):")
        if results['visualization']:
            print(f"   • file://{os.path.abspath(results['visualization']['3d_flight_path'])}")
        
        print(f"\n✨ All outputs in '{output_dir}' folder.")
        print("="*70)
        
        
        
        logger.info(f"✅ Application completed successfully: {output_dir}")
        
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Stopped by user.")
        logger.info("Application stopped by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        logger.error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    # Check command line arguments
    if len(sys.argv) == 1:
        print("\nℹ️  No arguments specified. Running in default mode...")
        print("📌 For options: python src/main.py --help")
        print("📌 For quick test: python src/main.py --duration 60")
        print()
    
    # Run main application
    sys.exit(main())
