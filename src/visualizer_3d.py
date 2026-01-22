"""
3D Drone Flight Visualizer
Realistic 3D flight visualization and simulation.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
import webbrowser
import os
from datetime import datetime

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Drone3DVisualizer:
    """
    3D Drone flight visualizer.
    
    Realistic 3D visualization for Baykar TB2-like drone.
    """
    
    def __init__(self, telemetry_data: pd.DataFrame):
        """
        Initialize 3D visualizer.
        
        Args:
            telemetry_data: Telemetry data to visualize
        """
        self.data = telemetry_data.copy()
        self.figures: Dict[str, go.Figure] = {}
        
        logger.info(f"3D Visualizer initialized: {len(self.data)} samples")
    
    def create_3d_flight_path(self, show_anomalies: bool = True, 
                             color_by: str = 'motor_temp_c') -> go.Figure:
        """
        Create 3D flight path.
        
        Args:
            show_anomalies: Highlight anomalies
            color_by: Parameter for coloring
        
        Returns:
            go.Figure: 3D graph figure
        """
        logger.info("Creating 3D flight path...")
        
        try:
            # Basic 3D scatter plot
            fig = go.Figure()
            
            # Flight path line
            fig.add_trace(go.Scatter3d(
                x=self.data['longitude'],
                y=self.data['latitude'],
                z=self.data['altitude_m'],
                mode='lines',
                line=dict(
                    color=self.data[color_by] if color_by in self.data.columns else 'blue',
                    colorscale='Viridis',
                    width=4,
                    showscale=True,
                    colorbar=dict(title=color_by.replace('_', ' ').title())
                ),
                name='Flight Path',
                hovertemplate=(
                    'Longitude: %{x:.6f}<br>'
                    'Latitude: %{y:.6f}<br>'
                    'Altitude: %{z:.0f} m<br>'
                    'Speed: %{customdata[0]:.1f} m/s<br>'
                    'Battery: %{customdata[1]:.0f}%<br>'
                    'Temp: %{customdata[2]:.1f}°C'
                ),
                customdata=np.column_stack((
                    self.data['speed_mps'],
                    self.data['battery_percent'],
                    self.data['motor_temp_c']
                ))
            ))
            
            # Start and end points
            fig.add_trace(go.Scatter3d(
                x=[self.data['longitude'].iloc[0]],
                y=[self.data['latitude'].iloc[0]],
                z=[self.data['altitude_m'].iloc[0]],
                mode='markers',
                marker=dict(size=10, color='green', symbol='circle'),
                name='Takeoff',
                hovertemplate='TAKEOFF<br>'
            ))
            
            fig.add_trace(go.Scatter3d(
                x=[self.data['longitude'].iloc[-1]],
                y=[self.data['latitude'].iloc[-1]],
                z=[self.data['altitude_m'].iloc[-1]],
                mode='markers',
                marker=dict(size=10, color='red', symbol='circle'),
                name='Landing',
                hovertemplate='LANDING<br>'
            ))
            
            # Show anomalies (if any)
            if show_anomalies and 'is_anomaly' in self.data.columns:
                anomalies = self.data[self.data['is_anomaly']]
                if len(anomalies) > 0:
                    fig.add_trace(go.Scatter3d(
                        x=anomalies['longitude'],
                        y=anomalies['latitude'],
                        z=anomalies['altitude_m'],
                        mode='markers',
                        marker=dict(
                            size=8,
                            color='red',
                            symbol='x',
                            line=dict(width=2, color='white')
                        ),
                        name='Anomalies',
                        hovertemplate='🚨 ANOMALY<br>'
                    ))
            
            # Set camera angle
            camera = dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
            
            # Layout settings
            fig.update_layout(
                title=dict(
                    text='3D Drone Flight Path - Baykar TB2-like',
                    font=dict(size=20, family="Arial Black")
                ),
                scene=dict(
                    xaxis_title='Longitude',
                    yaxis_title='Latitude',
                    zaxis_title='Altitude (m)',
                    camera=camera,
                    aspectmode='manual',
                    aspectratio=dict(x=2, y=1, z=0.5)
                ),
                scene_camera=camera,
                width=1200,
                height=800,
                showlegend=True,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01
                ),
                margin=dict(l=0, r=0, b=0, t=40)
            )
            
            logger.info("3D flight path created")
            self.figures['3d_flight_path'] = fig
            return fig
            
        except Exception as e:
            logger.error(f"Error creating 3D flight path: {e}")
            raise
    
    def create_dashboard(self) -> go.Figure:
        """
        Create comprehensive dashboard.
        
        Returns:
            go.Figure: Dashboard figure
        """
        logger.info("Creating dashboard...")
        
        try:
            # 2 rows, 3 columns subplot
            fig = make_subplots(
                rows=2, cols=3,
                specs=[
                    [{'type': 'scene'}, {'type': 'xy'}, {'type': 'xy'}],
                    [{'type': 'xy'}, {'type': 'xy'}, {'type': 'xy'}]
                ],
                subplot_titles=(
                    '3D Flight Path',
                    'Altitude and Speed',
                    'Battery and Temperature',
                    'Parameter Trends',
                    'Anomaly Distribution',
                    'GPS Map'
                ),
                vertical_spacing=0.1,
                horizontal_spacing=0.08
            )
            
            # 1. 3D Flight Path (top left)
            fig.add_trace(
                go.Scatter3d(
                    x=self.data['longitude'],
                    y=self.data['latitude'],
                    z=self.data['altitude_m'],
                    mode='lines',
                    line=dict(color='blue', width=3),
                    name='3D Path'
                ),
                row=1, col=1
            )
            
            # 2. Altitude and Speed (top right)
            fig.add_trace(
                go.Scatter(
                    x=self.data.index,
                    y=self.data['altitude_m'],
                    mode='lines',
                    name='Altitude',
                    line=dict(color='green', width=2)
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.data.index,
                    y=self.data['speed_mps'],
                    mode='lines',
                    name='Speed',
                    line=dict(color='orange', width=2),
                    yaxis='y2'
                ),
                row=1, col=2
            )
            
            # 3. Battery and Temperature (top right 2)
            fig.add_trace(
                go.Scatter(
                    x=self.data.index,
                    y=self.data['battery_percent'],
                    mode='lines',
                    name='Battery',
                    line=dict(color='purple', width=2)
                ),
                row=1, col=3
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.data.index,
                    y=self.data['motor_temp_c'],
                    mode='lines',
                    name='Temperature',
                    line=dict(color='red', width=2),
                    yaxis='y2'
                ),
                row=1, col=3
            )
            
            # 4. Parameter Trends (bottom left)
            colors = ['blue', 'green', 'red', 'orange', 'purple']
            params_to_plot = ['altitude_m', 'speed_mps', 'battery_percent', 
                            'motor_temp_c', 'vibration'][:3]
            
            for i, param in enumerate(params_to_plot):
                if param in self.data.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=self.data.index,
                            y=self.data[param],
                            mode='lines',
                            name=param.replace('_', ' '),
                            line=dict(color=colors[i % len(colors)], width=2)
                        ),
                        row=2, col=1
                    )
            
            # 5. Anomaly Distribution (bottom middle)
            if 'is_anomaly' in self.data.columns:
                anomalies = self.data[self.data['is_anomaly']]
                if len(anomalies) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=anomalies.index,
                            y=[1] * len(anomalies),
                            mode='markers',
                            name='Anomalies',
                            marker=dict(
                                size=10,
                                color='red',
                                symbol='x',
                                line=dict(width=2, color='white')
                            )
                        ),
                        row=2, col=2
                    )
            
            # 6. GPS Map (bottom right)
            fig.add_trace(
                go.Scatter(
                    x=self.data['longitude'],
                    y=self.data['latitude'],
                    mode='lines+markers',
                    name='GPS Path',
                    line=dict(color='blue', width=2),
                    marker=dict(size=4, color=self.data['altitude_m'], 
                              colorscale='Viridis', showscale=True)
                ),
                row=2, col=3
            )
            
            # Layout settings
            fig.update_layout(
                title=dict(
                    text='Drone Flight Dashboard - Baykar TB2 Simulation',
                    font=dict(size=24, family="Arial Black")
                ),
                height=1000,
                width=1600,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                template="plotly_dark"
            )
            
            # Axis titles
            fig.update_xaxes(title_text="Time (sample)", row=2, col=1)
            fig.update_yaxes(title_text="Value", row=2, col=1)
            
            fig.update_xaxes(title_text="Sample No", row=2, col=2)
            fig.update_yaxes(title_text="Anomaly", row=2, col=2)
            
            fig.update_xaxes(title_text="Longitude", row=2, col=3)
            fig.update_yaxes(title_text="Latitude", row=2, col=3)
            
            logger.info("Dashboard created")
            self.figures['dashboard'] = fig
            return fig
            
        except Exception as e:
            logger.error(f"Error creating dashboard: {e}")
            raise
    
    def create_realistic_drone_model(self) -> go.Figure:
        """
        Create realistic 3D drone model (TB2-like).
        
        Returns:
            go.Figure: 3D drone model
        """
        logger.info("Creating realistic drone model...")
        
        try:
            # TB2-like drone geometry
            # Body
            body_length = 6.5  # meters
            body_width = 0.8   # meters
            body_height = 0.6  # meters
            
            # Wing
            wingspan = 12.0    # meters
            wing_chord = 1.2   # meters
            
            # Tail
            tail_width = 2.5   # meters
            tail_height = 1.0  # meters
            
            fig = go.Figure()
            
            # Body (cylinder-like)
            x_body = np.linspace(-body_length/2, body_length/2, 20)
            y_body = np.array([body_width/2 * np.cos(theta) for theta in np.linspace(0, 2*np.pi, 20)])
            z_body = np.array([body_height/2 * np.sin(theta) for theta in np.linspace(0, 2*np.pi, 20)])
            
            fig.add_trace(go.Mesh3d(
                x=x_body,
                y=y_body,
                z=z_body,
                color='gray',
                opacity=0.8,
                name='Body'
            ))
            
            # Right wing
            x_wing_right = np.linspace(-wing_chord/2, wing_chord/2, 10)
            y_wing_right = np.linspace(0, wingspan/2, 10)
            z_wing_right = np.zeros((10, 10))
            
            fig.add_trace(go.Surface(
                x=x_wing_right,
                y=y_wing_right,
                z=z_wing_right,
                colorscale=[[0, 'gray'], [1, 'darkgray']],
                showscale=False,
                name='Right Wing'
            ))
            
            # Left wing
            x_wing_left = np.linspace(-wing_chord/2, wing_chord/2, 10)
            y_wing_left = np.linspace(0, -wingspan/2, 10)
            z_wing_left = np.zeros((10, 10))
            
            fig.add_trace(go.Surface(
                x=x_wing_left,
                y=y_wing_left,
                z=z_wing_left,
                colorscale=[[0, 'gray'], [1, 'darkgray']],
                showscale=False,
                name='Left Wing'
            ))
            
            # Tail
            x_tail = np.linspace(body_length/2, body_length/2 + 1, 10)
            y_tail = np.linspace(-tail_width/2, tail_width/2, 10)
            z_tail = np.linspace(-tail_height/2, tail_height/2, 10)
            
            fig.add_trace(go.Mesh3d(
                x=x_tail.flatten(),
                y=y_tail.flatten(),
                z=z_tail.flatten(),
                color='lightgray',
                opacity=0.7,
                name='Tail'
            ))
            
            # Motor/Thrust
            fig.add_trace(go.Scatter3d(
                x=[-body_length/2 + 0.5],
                y=[0],
                z=[0],
                mode='markers',
                marker=dict(
                    size=15,
                    color='orange',
                    symbol='circle',
                    opacity=0.8
                ),
                name='Motor'
            ))
            
            # Layout
            fig.update_layout(
                title=dict(
                    text='Baykar TB2-like Drone - 3D Model',
                    font=dict(size=18)
                ),
                scene=dict(
                    xaxis_title='X (m)',
                    yaxis_title='Y (m)',
                    zaxis_title='Z (m)',
                    aspectmode='manual',
                    aspectratio=dict(x=2, y=1, z=0.5),
                    camera=dict(
                        up=dict(x=0, y=0, z=1),
                        center=dict(x=0, y=0, z=0),
                        eye=dict(x=1.5, y=1.5, z=1)
                    )
                ),
                width=800,
                height=600,
                showlegend=True
            )
            
            logger.info("Drone model created")
            self.figures['drone_model'] = fig
            return fig
            
        except Exception as e:
            logger.error(f"Error creating drone model: {e}")
            raise
    
    def save_plot(self, fig: go.Figure, filename: str, 
                 format: str = 'html') -> str:
        """
        Save plot.
        
        Args:
            fig: Figure to save
            filename: File name (without extension)
            format: 'html', 'png', 'jpeg', 'pdf'
        
        Returns:
            str: Saved file path
        """
        try:
            # Create output folder
            os.makedirs('outputs', exist_ok=True)
            
            filepath = f"outputs/{filename}.{format}"
            
            if format == 'html':
                fig.write_html(filepath)
                logger.info(f"HTML saved: {filepath}")
                
                # Open in browser
                webbrowser.open(f'file://{os.path.abspath(filepath)}')
                
            elif format in ['png', 'jpeg', 'pdf', 'svg']:
                fig.write_image(filepath)
                logger.info(f"{format.upper()} saved: {filepath}")
            
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving plot: {e}")
            # Try saving as HTML
            try:
                filepath = f"outputs/{filename}.html"
                fig.write_html(filepath)
                logger.info(f"Saved as HTML: {filepath}")
                return filepath
            except:
                raise
    
    def show_all_visualizations(self):
        """Create and show all visualizations."""
        logger.info("Creating all visualizations...")
        
        try:
            # 1. 3D flight path
            flight_3d = self.create_3d_flight_path()
            self.save_plot(flight_3d, '3d_flight_path', 'html')
            
            # 2. Dashboard
            dashboard = self.create_dashboard()
            self.save_plot(dashboard, 'flight_dashboard', 'html')
            
            # 3. Drone model
            drone_model = self.create_realistic_drone_model()
            self.save_plot(drone_model, 'drone_model', 'html')
            
            logger.info("All visualizations completed!")
            print("\n🎉 Visualizations completed!")
            print("📁 Outputs in 'outputs/' folder:")
            print("   • 3d_flight_path.html - 3D flight path")
            print("   • flight_dashboard.html - Full dashboard")
            print("   • drone_model.html - Drone 3D model")
            
        except Exception as e:
            logger.error(f"Error during visualization: {e}")


def test_visualizer():
    """Test the visualizer."""
    print("🧪 Starting 3D Visualizer Test...")
    print("=" * 50)
    
    try:
        # First create test data with simulator
        from simulator import DroneTelemetrySimulator
        
        print("1. Creating test data...")
        sim = DroneTelemetrySimulator(flight_duration=120, sampling_rate=0.5)
        test_data = sim.generate_normal_flight()
        test_data = sim.inject_anomalies(test_data, ['battery_drop', 'motor_overheat'])
        
        print(f"   ✅ Test data ready: {len(test_data)} samples")
        
        # Initialize visualizer
        print("\n2. Initializing 3D Visualizer...")
        visualizer = Drone3DVisualizer(test_data)
        
        # Create 3D flight path
        print("\n3. Creating 3D flight path...")
        fig_3d = visualizer.create_3d_flight_path()
        print("   ✅ 3D flight path created")
        
        # Create dashboard
        print("\n4. Creating dashboard...")
        fig_dash = visualizer.create_dashboard()
        print("   ✅ Dashboard created")
        
        # Create drone model
        print("\n5. Creating drone model...")
        fig_model = visualizer.create_realistic_drone_model()
        print("   ✅ Drone model created")
        
        # Save as HTML
        print("\n6. Saving HTML files...")
        visualizer.save_plot(fig_3d, 'test_3d_flight', 'html')
        visualizer.save_plot(fig_dash, 'test_dashboard', 'html')
        visualizer.save_plot(fig_model, 'test_drone_model', 'html')
        
        print("\n🎉 3D Visualizer test completed successfully!")
        print("📂 Outputs saved as HTML files in 'outputs/' folder.")
        print("🌐 Automatically opened in browser (if not, check outputs/ folder).")
        
    except ImportError as e:
        print(f"❌ Required packages not installed: {e}")
        print("   📌 Run these commands:")
        print("      pip install plotly kaleido dash")
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run visualizer test when executed directly
    test_visualizer()