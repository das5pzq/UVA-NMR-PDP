"""
Complete Liverpool CW NMR Scanning System - Multi-Acquisition Version
Collects 500 acquisitions with sawtooth waveform
Saves as 500×500 array (each row = one acquisition)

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


def generate_sawtooth_waveform(steps, amplitude, offset):
    """
    Generate sawtooth waveform for frequency sweep.
    
    Parameters:
    -----------
    steps : int
        Number of steps in the sawtooth (will generate +1 extra to account for DC offset)
    amplitude : float
        Peak-to-peak amplitude of the waveform
    offset : float
        DC offset of the waveform
    
    Returns:
    --------
    numpy.ndarray
        Generated waveform (with extra step at start to be discarded during acquisition)
    """
    # Sawtooth wave: linear ramp up, sharp drop
    # Generate +1 extra step to compensate for DC offset at start
    waveform = np.linspace(0, 1, steps + 1, endpoint=False)
    waveform = amplitude * (waveform - 0.5) + offset
    
    return waveform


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


def nmr_cw_scan_sawtooth(
    device_name="Dev3",
    num_sweeps=10,
    scan_freq=15287.0,
    steps=500,
    amplitude=2.0,
    offset=0.0,
    ao_channel="ao0",
    ai_channel="ai1",
    rf_instrument=None,
    acquisition_num=1,
    verbose=True,
):
    """
    Perform a single sawtooth NMR scan acquisition.
    
    Parameters:
    -----------
    steps : int
        Number of steps in the sawtooth (default: 500)
    num_sweeps : int
        Number of sweeps to average (default: 10)
    acquisition_num : int
        Current acquisition number (for display)
    verbose : bool
        Print detailed information (default: True)
    
    Returns:
    --------
    numpy.ndarray
        Processed data averaged over all sweeps (length = steps)
    """
    
    # Generate sawtooth waveform and tile it for all sweeps
    waveform = generate_sawtooth_waveform(steps, amplitude, offset)
    
    # For sawtooth: steps + 1 samples total, first sample discarded
    total_steps_with_offset = steps + 1
    total_samples = num_sweeps * total_steps_with_offset
    waveform_all_sweeps = np.tile(waveform, num_sweeps)
    
    if verbose and acquisition_num == 1:
        step_period = 1.0 / scan_freq
        print("="*70)
        print(f"LIVERPOOL CW NMR SCANNING SYSTEM - SAWTOOTH MODE")
        print("="*70)
        print(f"Device: {device_name}")
        print(f"AO channel (FM output): {ao_channel}")
        print(f"AI channel (detector): {ai_channel}")
        print(f"Waveform type: SAWTOOTH")
        print(f"Steps per acquisition: {steps}")
        print(f"Sweeps per acquisition: {num_sweeps}")
        print(f"Samples per sweep: {total_steps_with_offset} (first sample discarded)")
        print(f"Total samples per acquisition: {total_samples}")
        print(f"Scan frequency: {scan_freq} Hz")
        print(f"Step period: {step_period*1000:.3f} ms")
        print(f"Sweep amplitude: {amplitude} V")
        print(f"Sweep offset: {offset} V")
        print("="*70)
    
    # Perform acquisition
    acquired_data = None
    
    try:
        with ni.Task() as ao_task, ni.Task() as ai_task, ni.Task() as co_task:
            
            # Configure CO (counter output) to generate MASTER CLOCK
            # This is the phase-locked timing source for both AO and AI
            half_period = 1.0 / (2.0 * scan_freq)  # Half period in seconds
            co_task.co_channels.add_co_pulse_chan_time(
                counter=f"{device_name}/ctr0",
                high_time=half_period,
                low_time=half_period
            )
            co_task.timing.cfg_implicit_timing(
                sample_mode=AcquisitionType.CONTINUOUS
            )
            
            if verbose and acquisition_num == 1:
                print(f"\n✓ CO configured: ctr0 (Master Clock)")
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
            
            if verbose and acquisition_num == 1:
                print(f"✓ AO configured: {ao_channel}")
                print(f"  Outputs SAWTOOTH wave to RF generator FM input")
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
            
            # Export AI convert clock to PFI2 for debugging/monitoring
            ai_task.export_signals.export_signal(
                signal_id=Signal.AI_CONVERT_CLOCK,
                output_terminal=f"/{device_name}/PFI2"
            )
            
            if verbose and acquisition_num == 1:
                print(f"✓ AI configured: {ai_channel}")
                print(f"  Reads NMR detector output")
                print(f"  Clock source: Ctr0InternalOutput (phase-locked)")
                print(f"  AI convert clock exported to PFI2 (for monitoring)")
                print(f"\n  ⚡ PHASE-LOCKED: Both AO and AI use Ctr0 clock")
                print(f"  🔒 PHASE-SYNCHRONIZED: AO starts exactly when AI starts")
            
            ao_task.write(waveform_all_sweeps, auto_start=False)
            
            if verbose and acquisition_num == 1:
                print(f"✓ Waveform loaded to AO buffer:")
                print(f"  Single sweep: {len(waveform)} samples")
                print(f"  Total (all {num_sweeps} sweeps): {len(waveform_all_sweeps)} samples")

            # Verify RF is on
            if rf_instrument:
                try:
                    rf_instrument.write(":OUTPUT:STATE ON")
                except:
                    pass
            
            # Start tasks in proper order for phase-locked and phase-synchronized acquisition
            # 1. Start CO first (generates master clock)
            # 2. Start AO (armed, waiting for AI start trigger)
            # 3. Start AI (triggers itself and AO simultaneously)
            
            co_task.start()
            ao_task.start()
            ai_task.start()
            
            if verbose and acquisition_num == 1:
                print("\n  ⚡ Phase-locked to Ctr0 clock")
                print("  🔒 Phase-synchronized: AO waveform and AI acquisition start together")
            
            # Acquire data
            start_time = time.time()
            
            acquired_data = ai_task.read(
                number_of_samples_per_channel=total_samples,
                timeout=total_samples / scan_freq + 10
            )
            
            elapsed = time.time() - start_time
            
            if isinstance(acquired_data, list):
                acquired_data = np.array(acquired_data)
            
            # Stop tasks in reverse order
            ai_task.stop()
            ao_task.stop()
            co_task.stop()
            
    except Exception as e:
        print(f"\n❌ Error during acquisition {acquisition_num}: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Process data: reshape, remove first sample, average over sweeps
    data_reshaped = acquired_data.reshape(num_sweeps, total_steps_with_offset)
    data_reshaped = data_reshaped[:, 1:]  # Remove first sample from each sweep
    processed_data = np.mean(data_reshaped, axis=0)  # Average over all sweeps
    
    return processed_data


def run_multi_acquisition_experiment(
    device_name="Dev3",
    num_acquisitions=500,
    num_sweeps=10,
    scan_freq=15287.0,
    steps=500,
    amplitude=2.0,
    offset=0.0,
    rf_generator_resource="GPIB0::28::INSTR",
    rf_center_freq_mhz=213.0,
    rf_fm_deviation_khz=400,
    rf_power_mv=200,
):
    """
    Run multiple acquisitions and collect results as a 2D array.
    
    Parameters:
    -----------
    num_acquisitions : int
        Number of acquisitions to perform (default: 500)
    num_sweeps : int
        Number of sweeps per acquisition (default: 10)
    steps : int
        Number of steps per acquisition (default: 500)
    
    Returns:
    --------
    numpy.ndarray
        2D array of shape (num_acquisitions, steps)
    """
    print("\n" + "#"*70)
    print("MULTI-ACQUISITION NMR EXPERIMENT - SAWTOOTH MODE")
    print(f"{num_acquisitions} acquisitions × {num_sweeps} sweeps each")
    print(f"Output array shape: {num_acquisitions} × {steps}")
    print("#"*70)
    
    # Connect to RF generator once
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
    
    # Initialize result array
    result_array = np.zeros((num_acquisitions, steps))
    
    print("\n" + "="*70)
    print("STARTING DATA ACQUISITION")
    print("="*70)
    
    start_total = time.time()
    
    try:
        for acq_num in range(1, num_acquisitions + 1):
            # Print progress every 10 acquisitions
            if acq_num == 1 or acq_num % 10 == 0 or acq_num == num_acquisitions:
                print(f"\n[Acquisition {acq_num}/{num_acquisitions}] Running {num_sweeps} sweeps...")
            
            processed_data = nmr_cw_scan_sawtooth(
                device_name=device_name,
                num_sweeps=num_sweeps,
                scan_freq=scan_freq,
                steps=steps,
                amplitude=amplitude,
                offset=offset,
                rf_instrument=rf_instrument,
                acquisition_num=acq_num,
                verbose=(acq_num == 1)  # Only print details for first acquisition
            )
            
            result_array[acq_num - 1, :] = processed_data
            
            # Show progress bar every 50 acquisitions
            if acq_num % 50 == 0:
                progress = (acq_num / num_acquisitions) * 100
                elapsed = time.time() - start_total
                est_total = (elapsed / acq_num) * num_acquisitions
                est_remaining = est_total - elapsed
                print(f"  Progress: {progress:.1f}% complete | "
                      f"Elapsed: {elapsed:.1f}s | "
                      f"Est. remaining: {est_remaining:.1f}s")
        
    finally:
        # Turn off RF and close connection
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
    
    total_time = time.time() - start_total
    
    print("\n\n" + "="*70)
    print("✅ ALL ACQUISITIONS COMPLETE")
    print("="*70)
    print(f"Total acquisitions: {num_acquisitions}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average time per acquisition: {total_time/num_acquisitions:.3f} seconds")
    print(f"Result array shape: {result_array.shape}")
    print("="*70)
    
    return result_array


if __name__ == "__main__":
    print("\n" + "#"*70)
    print("LIVERPOOL CW NMR SYSTEM - MULTI-ACQUISITION SAWTOOTH")
    print("#"*70)
    
    # Device configuration
    device = input("\nEnter device name [Dev3]: ").strip() or "Dev3"
    
    # Scan parameters
    print("\nAcquisition parameters:")
    num_acquisitions = int(input("  Number of acquisitions (rows) [500]: ").strip() or "500")
    num_sweeps = int(input("  Number of sweeps per acquisition [10]: ").strip() or "10")
    steps = int(input("  Number of steps per acquisition (columns) [500]: ").strip() or "500")
    scan_freq = float(input("  Scan frequency (Hz) [15287]: ").strip() or "15287")
    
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
    
    # Calculate estimated time
    samples_per_acq = num_sweeps * (steps + 1)
    time_per_acq = samples_per_acq / scan_freq
    estimated_total = time_per_acq * num_acquisitions
    
    print("\n" + "="*70)
    print("CONFIGURATION SUMMARY")
    print("="*70)
    print(f"Experiment design:")
    print(f"  {num_acquisitions} acquisitions")
    print(f"  {num_sweeps} sweeps per acquisition")
    print(f"  {steps} steps per acquisition")
    print(f"  Output array: {num_acquisitions} × {steps}")
    print(f"\nTiming:")
    print(f"  Scan frequency: {scan_freq} Hz")
    print(f"  Time per acquisition: ~{time_per_acq:.3f} seconds")
    print(f"  Estimated total time: ~{estimated_total/60:.1f} minutes")
    print(f"\nPhysical connections required:")
    print(f"  1. DAQ {device}/ao0 (DAC0OUT) → RF Generator FM Input")
    print(f"  2. RF Generator output → NMR sample")
    print(f"  3. NMR detector output → DAQ {device}/ai1 (ACH1)")
    print("="*70)
    
    input("\nPress ENTER to start experiment...")
    
    try:
        result_array = run_multi_acquisition_experiment(
            device_name=device,
            num_acquisitions=num_acquisitions,
            num_sweeps=num_sweeps,
            scan_freq=scan_freq,
            steps=steps,
            amplitude=amplitude,
            offset=offset,
            rf_generator_resource=rf_resource if use_rf else None,
            rf_center_freq_mhz=rf_freq,
            rf_fm_deviation_khz=rf_dev,
            rf_power_mv=rf_power
        )
        
        print("\n" + "="*70)
        print("✅ EXPERIMENT COMPLETE")
        print("="*70)
        
        # Plot results - show 2D data structure
        try:
            import matplotlib.pyplot as plt
            
            # Subtract baseline from each acquisition so data starts at y = 0
            result_array_baseline_subtracted = result_array - result_array[:, 0:1]
            
            # Plot first 10 acquisitions
            fig, axes = plt.subplots(1, 1, figsize=(14, 10))
            
            # Plot individual acquisitions
            num_to_plot = min(10, num_acquisitions)
            colors = plt.cm.viridis(np.linspace(0.2, 0.9, num_to_plot))
        

            # Plot 2D heatmap of all acquisitions (500 × 500)20
            im = axes.imshow(result_array_baseline_subtracted, aspect='auto', 
                              cmap='seismic', interpolation='nearest',
                              extent=[0, steps, num_acquisitions, 0])
            axes.set_title(f'Data: {num_acquisitions} × {steps}',
                           fontsize=12, fontweight='bold')
            axes.set_xlabel('Step Number', fontsize=10)
            axes.set_ylabel('Acquisition Number', fontsize=10)
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=axes)
            cbar.set_label('Signal (V)', rotation=270, labelpad=20)
            
            plt.tight_layout()
            plt.savefig('nmr_multi_acquisition_sawtooth.png', dpi=150, bbox_inches='tight')
            print("\n✓ Plot saved as 'nmr_multi_acquisition_sawtooth.png'")
            plt.show()
            
        except ImportError:
            print("matplotlib not available - skipping plot")
        except Exception as e:
            print(f"Error creating plot: {e}")
        
        # Save data
        save = input("\nSave data? (y/n) [y]: ").strip().lower() or 'y'
        if save == 'y':
            filename = input("  Filename [nmr_sawtooth_data.npz]: ").strip() or "nmr_sawtooth_data.npz"
            
            # Save complete dataset
            np.savez(filename,
                    data_array=result_array,
                    num_acquisitions=num_acquisitions,
                    num_sweeps=num_sweeps,
                    steps=steps,
                    scan_freq=scan_freq,
                    rf_center_freq=rf_freq,
                    rf_deviation=rf_dev,
                    amplitude=amplitude,
                    offset=offset,
                    waveform_type='sawtooth')
            print(f"✓ Data saved to {filename}")
            print(f"  Array shape: {result_array.shape}")
            print(f"  Each row contains {steps} points from one acquisition ({num_sweeps} sweeps averaged)")
            
            # Also save as simple CSV for easy loading
            save_csv = input("\n  Also save as CSV? (y/n) [n]: ").strip().lower()
            if save_csv == 'y':
                csv_filename = filename.replace('.npz', '.csv')
                np.savetxt(csv_filename, result_array, delimiter=',', fmt='%.6f')
                print(f"✓ CSV saved to {csv_filename}")
        
    except KeyboardInterrupt:
        print("\n\n❌ Experiment interrupted by user")
    except Exception as e:
        print(f"\n❌ Experiment failed: {e}")
        import traceback
        traceback.print_exc()
