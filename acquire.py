import nidaqmx as ni
from nidaqmx.constants import AcquisitionType, Edge, TerminalConfiguration

# def take_data(device_name, channel_name, sample_rate, num_samples):
    # with ni.Task() as task:
    #     task.ai_channels.add_ai_voltage_chan(device_name, channel_name, min_val=-10.0, max_val=10.0)
    #     task.timing.cfg_samp_clk_timing(sample_rate, sample_mode=ni.constants.AcquisitionType.CONTINUOUS)
    #     data = task.read(num_samples)
    #     return data
    
def take_ai_data(device_name, channel_name, sample_rate, num_samples, terminal_config=TerminalConfiguration.RSE):
    '''
    Take AI data from the specified channel.
    Args:
        device_name (str): The name of the device.
        channel_name (str): The name of the channel.
        sample_rate (float): The sample rate in Hz.
        num_samples (int): The number of samples to take.
        terminal_config: Terminal configuration (TerminalConfiguration.RSE, DIFF, or NRSE). 
                         Default is RSE (Referenced Single-Ended).
    Returns:
        numpy.ndarray: The data from the channel.
    '''
    with ni.Task() as task:
        # Combine device_name and channel_name into proper format: "Dev1/ai0"
        if "/" in channel_name:
            physical_channel = channel_name
        else:
            physical_channel = f"{device_name}/{channel_name}"
        task.ai_channels.add_ai_voltage_chan(
            physical_channel, 
            min_val=-10.0, 
            max_val=10.0,
            terminal_config=terminal_config
        )
        task.timing.cfg_samp_clk_timing(sample_rate, sample_mode=ni.constants.AcquisitionType.FINITE, samps_per_chan=num_samples)
        data = task.read(num_samples)
        return data

def write_ao_data(device_name, channel_name, sample_rate, data):
    '''
    Write AO data to the specified channel.
    Args:
        device_name (str): The name of the device.
        channel_name (str): The name of the channel.
        sample_rate (float): The sample rate in Hz.
        data (numpy.ndarray): The data to write to the channel.
    '''
    with ni.Task() as task:
        # Combine device_name and channel_name into proper format: "Dev1/ao0"
        if "/" in channel_name:
            physical_channel = channel_name
        else:
            physical_channel = f"{device_name}/{channel_name}"
        task.ao_channels.add_ao_voltage_chan(physical_channel, min_val=-10.0, max_val=10.0)
        num_samples = len(data)
        task.timing.cfg_samp_clk_timing(sample_rate, sample_mode=ni.constants.AcquisitionType.FINITE, samps_per_chan=num_samples)
        task.write(data, auto_start=True)
        task.wait_until_done()

