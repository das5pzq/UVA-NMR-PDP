"""
Complete Liverpool CW NMR Scanning System
Synchronized DAQ + RF Generator frequency sweep

Signal Flow:
1. DAQ ao0 → RF Generator FM input (waveform)
2. RF Generator → NMR sample (frequency sweep)
3. NMR detector → DAQ ai1 (absorption signal)
"""
import numpy as np
import nidaqmx as ni
from nidaqmx.constants import AcquisitionType, TerminalConfiguration, Signal
import time

system = ni.system.System.local()


try:
    import pyvisa
    HAS_PYVISA = True
except ImportError:
    HAS_PYVISA = False
    print("Warning: pyvisa not available. RF generator functionality disabled.")


def generate_waveform(steps_up_down, amplitude, offset, waveform_type='triangle'):
    """
    Generate waveform for frequency sweep.
    
    Parameters:
    -----------
    steps_up_down : int
        Number of steps in each direction (up/down) - will generate +1 extra to account for DC offset
    amplitude : float
        Peak-to-peak amplitude of the waveform
    offset : float
        DC offset of the waveform
    waveform_type : str
        Type of waveform: 'triangle', 'sine', or 'sawtooth'
    
    Returns:
    --------
    numpy.ndarray
        Generated waveform (with extra step at start to be discarded during acquisition)
    """
    if waveform_type.lower() == 'triangle':
        # Triangle wave: linear ramp up then linear ramp down
        # Generate +1 extra step in each direction to compensate for DC offset at start
        up_scan = np.linspace(0, 1, steps_up_down + 1, endpoint=False)
        down_scan = np.linspace(1, 0, steps_up_down + 1, endpoint=False)
        waveform = np.concatenate([up_scan, down_scan])
        waveform = amplitude * (waveform - 0.5) + offset
        
    elif waveform_type.lower() == 'sine':
        # Sine wave: smooth periodic oscillation
        # Generate +1 extra step to compensate for DC offset at start
        total_steps = (steps_up_down + 1) * 2
        t = np.linspace(0, 2*np.pi, total_steps, endpoint=False)
        waveform = amplitude * 0.5 * np.sin(t - np.pi/2) + offset
        
    elif waveform_type.lower() == 'sawtooth':
        # Sawtooth wave: linear ramp up, sharp drop
        # Generate +1 extra step to compensate for DC offset at start
        waveform = np.linspace(0, 1, steps_up_down + 1, endpoint=False)
        waveform = amplitude * (waveform - 0.5) + offset
        
    else:
        raise ValueError(f"Unknown waveform type: {waveform_type}. Must be 'triangle', 'sine', or 'sawtooth'")
    
    return waveform


def generate_triangle_wave(steps_up_down, amplitude, offset):
    """
    Generate triangle wave for frequency sweep.
    (Legacy function - maintained for backward compatibility)
    """
    return generate_waveform(steps_up_down, amplitude, offset, waveform_type='triangle')


def configure_rf_generator(instrument, center_freq_mhz, fm_deviation_khz, power_mv):
    """Configure RF generator for external FM modulation."""
    if instrument is None:
        return False
    
    try:
        print("\nConfiguring RF generator...")
        
        # Set center frequency
        instrument.write(f":SOURCE:FREQUENCY:CW {center_freq_mhz:.3f}MHz")
        print(f"  Center frequency: {center_freq_mhz} MHz")
        
        instrument.write(":SOURCE:FM1:SOURCE EXT1")
        instrument.write(f":SOURCE:FM1:DEVIATION {fm_deviation_khz}kHz")
        instrument.write(":SOURCE:FM1:EXTERNAL1:COUPLING DC")
        instrument.write(":SOURCE:FM1:STATE ON")
        instrument.write(":SOURCE:FM2:STATE OFF")
        print(f"  FM deviation: ±{fm_deviation_khz} kHz")
        print(f"  FM source: External (EXT1)")
        
        instrument.write(f":SOURCE:POWER:LEVEL:IMMEDIATE:AMPLITUDE {power_mv}mV")
        print(f"  Power level: {power_mv} mV")
        
        try:
            instrument.write(":OUTPUT:STATE ON")
        except:
            instrument.write(":OUTPUT ON")
        print(f"  RF output: ON")
        
        return True
        
    except Exception as e:
        print(f"Error configuring RF generator: {e}")
        return False


def nmr_cw_scan(
    device_name="Dev3",
    num_sweeps=100,
    scan_freq=1000.0,
    steps_up_down=500,
    amplitude=1.0,
    offset=0.0,
    ao_channel="ao0",
    ai_channel="ai1",
    rf_generator_resource="GPIB0::28::INSTR",
    rf_center_freq_mhz=213.0,
    rf_fm_deviation_khz=400,
    rf_power_mv=200,
    waveform_type='triangle',
):
    
    # Generate the selected waveform to send to RF generator FM input
    waveform = generate_waveform(steps_up_down, amplitude, offset, waveform_type=waveform_type)
    
    # Total steps for waveform (structure depends on waveform type)
    if waveform_type.lower() == 'triangle':
        total_steps_with_offset = (steps_up_down + 1) * 2
        total_steps = steps_up_down * 2  # Actual steps after removing first sample
    elif waveform_type.lower() == 'sine':
        total_steps_with_offset = (steps_up_down + 1) * 2
        total_steps = steps_up_down * 2
    elif waveform_type.lower() == 'sawtooth':

        total_steps_with_offset = steps_up_down + 1
        total_steps = steps_up_down
    
    print(f"Total steps (with DC offset compensation): {total_steps_with_offset}")
    print(f"Total steps (after removing first sample): {total_steps}")
    total_samples = num_sweeps * total_steps_with_offset
    waveform_all_sweeps = np.tile(waveform, num_sweeps)


    
    step_period = 1.0 / scan_freq
    
    print("="*70)
    print("LIVERPOOL CW NMR SCANNING SYSTEM")
    print("="*70)
    print(f"Device: {device_name}")
    print(f"AO channel (FM output): {ao_channel}")
    print(f"AI channel (detector): {ai_channel}")
    print(f"Waveform type: {waveform_type.upper()}")
    print(f"Sweeps: {num_sweeps}")
    print(f"Steps per sweep: {total_steps} ({steps_up_down} per half-cycle)")
    print(f"Samples acquired per sweep: {total_steps_with_offset} (first sample discarded)")
    print(f"Total samples: {total_samples}")
    print(f"Scan frequency: {scan_freq} Hz")
    print(f"Step period: {step_period*1000:.3f} ms")
    print(f"Sweep amplitude: ±{amplitude/2:.1f} V")
    print(f"Sweep offset: {offset:.1f} V")
    print("="*70)
    
    rf_instrument = None
    rm = None
    
    if HAS_PYVISA and rf_generator_resource:
        try:
            rm = pyvisa.ResourceManager()
            rf_instrument = rm.open_resource(rf_generator_resource)
            rf_instrument.timeout = 5000
            
            if configure_rf_generator(rf_instrument, rf_center_freq_mhz, 
                                     rf_fm_deviation_khz, rf_power_mv):
                print("\n✓ RF generator configured and ready")
                print(f"  Frequency range: {rf_center_freq_mhz - rf_fm_deviation_khz/1000:.3f} - "
                      f"{rf_center_freq_mhz + rf_fm_deviation_khz/1000:.3f} MHz")
            else:
                print("\n⚠ RF generator configuration failed")
                
        except Exception as e:
            print(f"\n⚠ Could not connect to RF generator: {e}")
            rf_instrument = None
    else:
        print("\n⚠ RF generator not available (pyvisa not installed or no resource specified)")
    
    # Perform acquisition
    acquired_data = None
    
    try:
        with ni.Task() as ao_task, ni.Task() as ai_task, ni.Task() as co_task:
            
            print("\n" + "-"*70)
            print("CONFIGURING DAQ")
            print("-"*70)
            
            # Configure CO (counter output) to generate MASTER CLOCK
            # This is the phase-locked timing source for both AO and AI
            # Frequency = 1 / (high_time + low_time)
            half_period = 1.0 / (2.0 * scan_freq)  # Half period in seconds
            co_task.co_channels.add_co_pulse_chan_time(
                counter=f"{device_name}/ctr0",
                high_time=half_period,
                low_time=half_period
            )
            co_task.timing.cfg_implicit_timing(
                sample_mode=AcquisitionType.CONTINUOUS
            )
            print(f"✓ CO configured: ctr0 (Master Clock)")
            print(f"  Generating {scan_freq} Hz clock for phase-locking")
            print(f"  Period: {1/scan_freq*1000:.3f} ms (high: {half_period*1e6:.3f} µs, low: {half_period*1e6:.3f} µs)")
            
            # Configure AO (drives RF generator FM input)
            # Phase-locked to CO master clock with synchronized start
            ao_task.ao_channels.add_ao_voltage_chan(
                f"{device_name}/{ao_channel}",
                min_val=-10.0,
                max_val=10.0
            )
            ao_task.timing.cfg_samp_clk_timing(
                source=f"/{device_name}/Ctr0InternalOutput",  # Use counter as clock source
                rate=scan_freq,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=total_samples 
            )
            # Synchronize AO start with AI start trigger
            ao_task.triggers.start_trigger.cfg_dig_edge_start_trig(
                trigger_source=f"/{device_name}/ai/StartTrigger"
            )
            print(f"✓ AO configured: {ao_channel}")
            print(f"  Outputs {waveform_type.upper()} wave to RF generator FM input")
            print(f"  Clock source: Ctr0InternalOutput (phase-locked)")
            print(f"  Start trigger: ai/StartTrigger (phase-synchronized)")
            
            # Configure AI (reads NMR detector)
            # Phase-locked to same CO master clock
            ai_task.ai_channels.add_ai_voltage_chan(
                f"{device_name}/{ai_channel}",
                terminal_config=TerminalConfiguration.DIFF,
                min_val=-10.0,
                max_val=10.0
            )
            ai_task.timing.cfg_samp_clk_timing(
                source=f"/{device_name}/Ctr0InternalOutput",  # Same clock source as AO
                rate=scan_freq,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=total_samples
            )
            print(f"✓ AI configured: {ai_channel}")
            print(f"  Reads NMR detector output")
            print(f"  Clock source: Ctr0InternalOutput (phase-locked)")
            
            # Export AI convert clock to PFI2 for debugging/monitoring
            ai_task.export_signals.export_signal(
                signal_id=Signal.AI_CONVERT_CLOCK,
                output_terminal=f"/{device_name}/PFI2"
            )
            print(f"  AI convert clock exported to PFI2 (for monitoring)")
            print(f"\n  ⚡ PHASE-LOCKED: Both AO and AI use Ctr0 clock")
            print(f"  🔒 PHASE-SYNCHRONIZED: AO starts exactly when AI starts")
            
            
            print(f"✓ AI configured: {ai_channel}")
            print(f"  Reads NMR detector output")
            print(f"  AI convert clock exported to PFI2")
            
            ao_task.write(waveform_all_sweeps, auto_start=False)
            print(f"✓ Waveform loaded to AO buffer:")
            print(f"  Single sweep: {len(waveform)} samples")
            print(f"  Total (all {num_sweeps} sweeps): {len(waveform_all_sweeps)} samples")


            # Verify RF is on
            if rf_instrument:
                try:
                    rf_instrument.write(":OUTPUT:STATE ON")
                    print("✓ RF output confirmed ON")
                except:
                    pass
            
            print("\n" + "-"*70)
            print("STARTING ACQUISITION")
            print("-"*70)
            
            # Start tasks in proper order for phase-locked and phase-synchronized acquisition
            # 1. Start CO first (generates master clock)
            # 2. Start AO (armed, waiting for AI start trigger)
            # 3. Start AI (triggers itself and AO simultaneously)
            
            co_task.start()
            print("  CO started (master clock generating)")
            
            ao_task.start()
            print("  AO armed (waiting for AI start trigger)")
            
            ai_task.start()
            print("  AI started (triggering AO simultaneously)")
            print("\n  ⚡ Phase-locked to Ctr0 clock")
            print("  🔒 Phase-synchronized: AO waveform and AI acquisition start together")
            
            # Acquire data
            print(f"\nAcquiring {num_sweeps} phase-locked, phase-synchronized sweeps...")
            start_time = time.time()
            
            acquired_data = ai_task.read(
                number_of_samples_per_channel=total_samples,
                timeout=total_samples / scan_freq + 10.0  # Add 10s safety margin
            )
            
            elapsed = time.time() - start_time
            
            if isinstance(acquired_data, list):
                acquired_data = np.array(acquired_data)
            
            print(f"✓ Acquired {len(acquired_data)} samples in {elapsed:.2f}s")
            print(f"  Expected time: {total_samples/scan_freq:.2f}s")
            print(f"  Actual rate: {len(acquired_data)/elapsed:.2f} Hz")
            
            # Stop tasks in reverse order
            ai_task.stop()
            ao_task.stop()
            co_task.stop()
            
            print("✓ All phase-locked, phase-synchronized sweeps complete")
            print(f"Elapsed time: {elapsed:.4f}s")
            
    except Exception as e:
        print(f"\n❌ Error during acquisition: {e}")
        import traceback
        traceback.print_exc()
        raise
        
    finally:
        # Turn off RF
        if rf_instrument:
            try:
                rf_instrument.write(":OUTPUT:STATE OFF")
                print("\n✓ RF output turned OFF")
            except:
                pass
            try:
                rf_instrument.close()
            except:
                pass
        if rm:
            try:
                rm.close()
            except:
                pass
    
    print("\n" + "-"*70)
    print("PROCESSING DATA")
    print("-"*70)
    
    # Reshape data and remove first sample from each sweep (DC offset compensation)
    data_reshaped = acquired_data.reshape(num_sweeps, total_steps_with_offset)
    data_reshaped = data_reshaped[:, 1:]  # Remove first sample from each sweep
    print(f"✓ Removed first sample from each sweep (DC offset compensation)")
    
    if waveform_type == 'triangle' or waveform_type == 'sine':
        up_data = data_reshaped[:, :steps_up_down]
        down_data = data_reshaped[:, steps_up_down+1:]  
        down_data = np.flip(down_data, axis=1)
        data = (up_data + down_data) / (2*num_sweeps)
        processed_data = np.mean(data, axis=0)
    elif waveform_type == 'sawtooth':
        data = data_reshaped
        processed_data = np.mean(data, axis=0)
    
    print(f"✓ Data processed")
    print(f"  Raw data shape: {acquired_data.shape}")
    print(f"  After DC offset removal: {data_reshaped.shape}")
    print(f"  Processed data shape: {processed_data.shape}")
    print(f"  Averaged over {num_sweeps} sweeps")
    
    return acquired_data, processed_data, waveform, data_reshaped


if __name__ == "__main__":
    print("\n" + "#"*70)
    print("LIVERPOOL CW NMR SYSTEM")
    print("#"*70)
    
    # Device configuration
    device = input("\nEnter device name [Dev3]: ").strip() or "Dev3"
    
    # Scan parameters
    print("\nScan parameters:")
    num_sweeps = int(input("  Number of sweeps [100]: ").strip() or "100")
    scan_freq = float(input("  Scan frequency (Hz) [15287]: ").strip() or "15287")
    steps = int(input("  Steps per direction [500]: ").strip() or "500")
    
    # Waveform type selection
    print("\nWaveform type:")
    print("  1. Triangle (linear ramp up and down)")
    print("  2. Sine (smooth oscillation)")
    print("  3. Sawtooth (linear ramp up, sharp drop)")
    waveform_choice = input("  Select waveform [1]: ").strip() or "1"
    waveform_map = {'1': 'triangle', '2': 'sine', '3': 'sawtooth'}
    waveform_type = waveform_map.get(waveform_choice, 'triangle')
    
    # Sweep voltage (controls RF frequency deviation)
    print("\nSweep voltage (controls RF frequency range):")
    amplitude = float(input("  Amplitude (V peak-to-peak) [2.0]: ").strip() or "2.0")
    offset = float(input("  Offset (V) [0.0]: ").strip() or "0.0")
    
    # RF generator
    print("\nRF Generator:")
    use_rf = input("  Use RF generator? (y/n) [y]: ").strip().lower() != 'n'
    
    if use_rf:
        rf_resource = input("  VISA resource [GPIB0::28::INSTR]: ").strip() or "GPIB0::28::INSTR"
        rf_freq = float(input("  Center frequency (MHz) [213.0]: ").strip() or "213.0")
        rf_dev = int(input("  FM deviation (kHz) [400]: ").strip() or "400")
        rf_power = int(input("  Power (mV) [200]: ").strip() or "200")
    else:
        print("\n⚠ WARNING: RF generator is required for NMR measurements!")
        print("  Continuing without RF - you will only see noise.")
        rf_resource = None
        rf_freq = 213.0
        rf_dev = 400
        rf_power = 200
    
    print("\n" + "="*70)
    print("CONFIGURATION SUMMARY")
    print("="*70)
    print(f"Physical connections required:")
    print(f"  1. DAQ {device}/ao0 (DAC0OUT) → RF Generator FM Input")
    print(f"  2. RF Generator output → NMR sample")
    print(f"  3. NMR detector output → DAQ {device}/ai1 (ACH1)")
    print("="*70)
    
    input("\nPress ENTER to start scan...")
    
    try:
        raw_data, processed_data, waveform, data_reshaped = nmr_cw_scan(
            device_name=device,
            num_sweeps=num_sweeps,
            scan_freq=scan_freq,
            steps_up_down=steps,
            amplitude=amplitude,
            offset=offset,
            rf_generator_resource=rf_resource if use_rf else None,
            rf_center_freq_mhz=rf_freq,
            rf_fm_deviation_khz=rf_dev,
            rf_power_mv=rf_power,
            waveform_type=waveform_type
        )
        
        print("\n" + "="*70)
        print("✅ SCAN COMPLETE")
        print("="*70)
        
        # Plot results
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 10))
            
            # Waveform (FM control voltage) - display without first sample to match processed data
            waveform_display = waveform[1:]  # Remove first sample for display
            axes[0].plot(waveform_display, 'b-', linewidth=1)
            axes[0].set_title(f'FM Control Voltage ({waveform_type.capitalize()} Wave)')
            axes[0].set_xlabel('Step Number')
            axes[0].set_ylabel('Voltage (V)')
            axes[0].grid(True)
            
            # Raw data (first sweep) - display without first sample
            first_sweep = data_reshaped[0]  # Already has first sample removed
            axes[1].plot(first_sweep, 'r-', linewidth=1)
            axes[1].set_title('Raw NMR Signal (First Sweep)')
            axes[1].set_xlabel('Sample Number')
            axes[1].set_ylabel('Detector Output (V)')
            axes[1].grid(True)
            
            # Processed data (averaged across all sweeps)
            axes[2].plot(processed_data, 'g-', linewidth=2)
            axes[2].set_title(f'NMR Spectrum (Averaged over {num_sweeps} sweeps)')
            axes[2].set_xlabel('Step Number')
            axes[2].set_ylabel('Signal (V)')
            axes[2].grid(True)
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("matplotlib not available - skipping plot")
        
        # Save data
        save = input("\nSave data? (y/n) [n]: ").strip().lower()
        if save == 'y':
            filename = input("  Filename [nmr_data.npz]: ").strip() or "nmr_data.npz"
            np.savez(filename,
                    raw=raw_data,
                    processed=processed_data,
                    waveform=waveform,
                    waveform_type=waveform_type,
                    num_sweeps=num_sweeps,
                    scan_freq=scan_freq,
                    rf_center_freq=rf_freq,
                    rf_deviation=rf_dev)
            print(f"✓ Data saved to {filename}")
        
    except Exception as e:
        print(f"\n❌ Scan failed: {e}")
        import traceback
        traceback.print_exc()
