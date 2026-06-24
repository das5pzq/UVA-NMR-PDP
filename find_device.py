import nidaqmx as ni

def query_devices():
    local_system = ni.system.System.local()
    driver_version = local_system.driver_version

    print('DAQmx {0}.{1}.{2}'.format(driver_version.major_version, driver_version.minor_version,
                                    driver_version.update_version))

    devices = []
    for device in local_system.devices:
        devices.append({
            'name': device.name,
            'product_category': device.product_category,
            'product_type': device.product_type
        })

    return devices