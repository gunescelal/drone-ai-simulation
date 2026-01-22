"""
Drone Telemetry Simulator
Flight data simulation for Baykar TB2-like drone.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DroneTelemetrySimulator:
    """
    Flight data simulator for Baykar TB2-like UAV.
    
    Attributes:
        flight_duration (int): Total flight duration (seconds)
        sampling_rate (float): Data sampling interval (seconds)
        num_samples (int): Total number of samples
        params (Dict): Drone parameters
    """
    
    def __init__(self, flight_duration: int = 300, sampling_rate: float = 1.0):
        """
        Initialize drone simulator.
        
        Args:
            flight_duration: Total flight duration (seconds)
            sampling_rate: Data sampling interval (seconds)
        """
        self.flight_duration = flight_duration
        self.sampling_rate = sampling_rate
        self.num_samples = int(flight_duration / sampling_rate)
        
        # Baykar TB2-like parameters
        self.params = {
            'max_altitude': 8200,           # meters (maximum altitude)
            'cruise_altitude': 5500,        # meters (cruise altitude)
            'max_speed': 70,                # m/s (maximum speed)
            'cruise_speed': 55,             # m/s (cruise speed)
            'battery_capacity': 100,        # % (battery capacity)
            'normal_temp_range': (25, 75),  # °C (normal motor temperature)
            'normal_vibration': (0.5, 2.5), # vibration units
            'takeoff_time_ratio': 0.2,      # takeoff duration ratio
            'landing_time_ratio': 0.2,      # landing duration ratio
        }
        
        logger.info(f"Simulator initialized: {flight_duration}s flight, "
                   f"{sampling_rate}s sampling interval")
    
    def generate_normal_flight(self) -> pd.DataFrame:
        """
        Generate telemetry data for a normal flight.
        
        Returns:
            pd.DataFrame: DataFrame containing drone telemetry data
        """
        logger.info("Generating normal flight data...")
        
        try:
            # Create timestamps
            timestamps = self._generate_timestamps()
            
            # Create flight phases
            telemetry_data = self._generate_flight_phases()
            
            # Combine all data
            telemetry_data['timestamp'] = timestamps
            
            # Create DataFrame
            df = pd.DataFrame(telemetry_data)
            
            logger.info(f"Normal flight data generated: {len(df)} samples")
            return df
            
        except Exception as e:
            logger.error(f"Error generating normal flight data: {e}")
            raise
    
    def _generate_timestamps(self) -> List[datetime]:
        """Generate timestamps."""
        start_time = datetime.now()
        return [
            start_time + timedelta(seconds=i * self.sampling_rate)
            for i in range(self.num_samples)
        ]
    
    def _generate_flight_phases(self) -> Dict[str, List[float]]:
        """
        Generate flight phases: takeoff, cruise, landing.
        
        Returns:
            Dict[str, List[float]]: All sensor data
        """
        # Calculate flight phases
        takeoff_samples = int(self.params['takeoff_time_ratio'] * self.num_samples)
        landing_samples = int(self.params['landing_time_ratio'] * self.num_samples)
        cruise_samples = self.num_samples - takeoff_samples - landing_samples
        
        # 1. ALTITUDE - meters
        altitude = np.zeros(self.num_samples)
        
        # Takeoff: 0 → cruise altitude
        altitude[:takeoff_samples] = np.linspace(
            0, self.params['cruise_altitude'], takeoff_samples
        )
        
        # Cruise: constant altitude
        altitude[takeoff_samples:takeoff_samples + cruise_samples] = \
            self.params['cruise_altitude']
        
        # Landing: cruise altitude → 0
        altitude[-landing_samples:] = np.linspace(
            self.params['cruise_altitude'], 0, landing_samples
        )
        
        # 2. SPEED - m/s
        speed = np.zeros(self.num_samples)
        
        # Takeoff: 0 → cruise speed
        speed[:takeoff_samples] = np.linspace(
            0, self.params['cruise_speed'], takeoff_samples
        )
        
        # Cruise: constant speed
        speed[takeoff_samples:takeoff_samples + cruise_samples] = \
            self.params['cruise_speed']
        
        # Landing: cruise speed → 0
        speed[-landing_samples:] = np.linspace(
            self.params['cruise_speed'], 0, landing_samples
        )
        
        # 3. BATTERY - %
        # Linear decline + random fluctuation
        battery_base = np.linspace(100, 20, self.num_samples)
        battery_noise = np.random.normal(0, 0.5, self.num_samples)
        battery = np.clip(battery_base + battery_noise, 15, 100)
        
        # 4. MOTOR TEMPERATURE - °C
        # Random fluctuation within normal range
        temp_mean = 50  # average temperature
        temp_std = 8    # standard deviation
        motor_temp = np.random.normal(temp_mean, temp_std, self.num_samples)
        motor_temp = np.clip(motor_temp, *self.params['normal_temp_range'])
        
        # 5. VIBRATION - units
        # Random within normal range
        vib_low, vib_high = self.params['normal_vibration']
        vibration = np.random.uniform(vib_low, vib_high, self.num_samples)
        
        # 6. GPS COORDINATES - degrees
        # Starting from Ankara with small movements
        lat_start, lon_start = 39.9334, 32.8597  # Ankara coordinates
        
        # Random walk for coordinates
        lat_movement = np.cumsum(np.random.normal(0, 0.00001, self.num_samples))
        lon_movement = np.cumsum(np.random.normal(0, 0.00001, self.num_samples))
        
        latitude = lat_start + lat_movement
        longitude = lon_start + lon_movement
        
        # 7. AIR PRESSURE - hPa
        # Pressure varies with altitude
        # Sea level: 1013.25 hPa, ~12 hPa decrease per 100m
        sea_level_pressure = 1013.25
        pressure = sea_level_pressure - (altitude / 100) * 12
        pressure += np.random.normal(0, 0.5, self.num_samples)  # add noise
        
        # 8. VERTICAL SPEED - m/s
        # Derivative of altitude
        vertical_speed = np.gradient(altitude, self.sampling_rate)
        
        # Collect all data in dictionary
        telemetry_data = {
            'timestamp': [],  # will be added later
            'altitude_m': altitude.tolist(),
            'speed_mps': speed.tolist(),
            'battery_percent': battery.tolist(),
            'motor_temp_c': motor_temp.tolist(),
            'vibration': vibration.tolist(),
            'latitude': latitude.tolist(),
            'longitude': longitude.tolist(),
            'pressure_hpa': pressure.tolist(),
            'vertical_speed_mps': vertical_speed.tolist(),
            'flight_phase': self._assign_flight_phases(takeoff_samples, cruise_samples, landing_samples)
        }
        
        return telemetry_data
    
    def _assign_flight_phases(self, takeoff_samples: int, 
                            cruise_samples: int, 
                            landing_samples: int) -> List[str]:
        """Label flight phases."""
        phases = []
        phases.extend(['takeoff'] * takeoff_samples)
        phases.extend(['cruise'] * cruise_samples)
        phases.extend(['landing'] * landing_samples)
        return phases
    
    def inject_anomalies(self, data: pd.DataFrame, 
                        anomaly_types: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Inject realistic anomalies into telemetry data.
        
        Args:
            data: Normal telemetry data
            anomaly_types: Types of anomalies to inject (None for all)
        
        Returns:
            pd.DataFrame: Data with anomalies
        """
        logger.info("Injecting anomalies...")
        
        if anomaly_types is None:
            anomaly_types = ['battery_drop', 'motor_overheat', 
                           'altitude_spike', 'vibration_high', 'gps_drift']
        
        df = data.copy()
        num_samples = len(df)
        
        for anomaly in anomaly_types:
            if anomaly == 'battery_drop' and 'battery_percent' in df.columns:
                # Sudden battery drop (e.g., at 40th second)
                anomaly_idx = min(40, num_samples - 1)
                df.loc[anomaly_idx, 'battery_percent'] = 8  # Critical level
                logger.info(f"Battery anomaly added: sample {anomaly_idx}")
                
            elif anomaly == 'motor_overheat' and 'motor_temp_c' in df.columns:
                # Motor overheating (50-55 seconds)
                start_idx = min(50, num_samples - 1)
                end_idx = min(55, num_samples - 1)
                df.loc[start_idx:end_idx, 'motor_temp_c'] = 95  # Dangerous temperature
                logger.info(f"Motor temperature anomaly added: "
                           f"seconds {start_idx}-{end_idx}")
                
            elif anomaly == 'altitude_spike' and 'altitude_m' in df.columns:
                # Sudden altitude change (70th second)
                anomaly_idx = min(70, num_samples - 1)
                df.loc[anomaly_idx, 'altitude_m'] = 9000  # Above maximum
                logger.info(f"Altitude anomaly added: sample {anomaly_idx}")
                
            elif anomaly == 'vibration_high' and 'vibration' in df.columns:
                # High vibration (80-85 seconds)
                start_idx = min(80, num_samples - 1)
                end_idx = min(85, num_samples - 1)
                df.loc[start_idx:end_idx, 'vibration'] = 6.0  # 3x normal
                logger.info(f"Vibration anomaly added: "
                           f"seconds {start_idx}-{end_idx}")
                
            elif anomaly == 'gps_drift' and all(col in df.columns for col in ['latitude', 'longitude']):
                # GPS drift (90-100 seconds)
                start_idx = min(90, num_samples - 1)
                end_idx = min(100, num_samples - 1)
                df.loc[start_idx:end_idx, 'latitude'] += 0.01  # Large shift
                df.loc[start_idx:end_idx, 'longitude'] += 0.01
                logger.info(f"GPS drift anomaly added: "
                           f"seconds {start_idx}-{end_idx}")
        
        logger.info("Anomalies successfully injected")
        return df
    
    def save_to_csv(self, data: pd.DataFrame, 
                   filename: str = "telemetry.csv") -> str:
        """
        Save telemetry data to CSV file.
        
        Args:
            data: DataFrame to save
            filename: File name
        
        Returns:
            str: Saved file path
        """
        try:
            # Create 'data/' folder if it doesn't exist
            import os
            os.makedirs('data', exist_ok=True)
            
            filepath = f"data/{filename}"
            data.to_csv(filepath, index=False)
            
            logger.info(f"Data saved: {filepath}")
            logger.info(f"   Rows: {len(data)}")
            logger.info(f"   Columns: {len(data.columns)}")
            
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            raise


def test_simulator():
    """Test the simulator."""
    print("🧪 Starting Simulator Test...")
    print("=" * 50)
    
    try:
        # Initialize simulator
        sim = DroneTelemetrySimulator(flight_duration=60, sampling_rate=0.5)
        
        # Generate normal flight data
        print("1. Generating normal flight data...")
        normal_data = sim.generate_normal_flight()
        print(f"   ✅ Samples generated: {len(normal_data)}")
        print(f"   📋 Columns: {list(normal_data.columns)}")
        
        # Show first 3 rows
        print("\n2. First 3 samples:")
        print(normal_data.head(3).to_string())
        
        # Inject anomalies
        print("\n3. Injecting anomalies...")
        anomaly_data = sim.inject_anomalies(normal_data, ['battery_drop', 'motor_overheat'])
        
        # Save to CSV
        print("\n4. Saving data...")
        csv_path = sim.save_to_csv(anomaly_data, 'test_telemetry.csv')
        print(f"   ✅ Saved: {csv_path}")
        
        # Basic statistics
        print("\n5. Basic statistics:")
        stats = anomaly_data.describe()
        print(stats.loc[['mean', 'std', 'min', 'max']].round(2).to_string())
        
        print("\n🎉 Simulator test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run simulator test when executed directly
    test_simulator()