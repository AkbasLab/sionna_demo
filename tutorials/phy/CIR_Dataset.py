#!/usr/bin/env python
# coding: utf-8

# # Channel Models from Datasets

# In this notebook, you will learn how to create a channel model from a [generator](https://wiki.python.org/moin/Generators). This can be used, e.g., to import datasets of channel impulse responses.

# * [Configuration and Imports](#Configuration-and-Imports)
# * [Simulation Parameters](#Simulation-Parameters)
# * [Creating a Simple Dataset](#Creating-a-Simple-Dataset)
# * [Generators](#Generators)
# * [Use the Channel Model for OFDM Transmissions](#Use-the-Channel-Model-for-OFDM-Transmissions)

# ## Configuration and Imports

# In[1]:


# Import Sionna
try:
    import sionna.phy
except ImportError as e:
    import os
    import sys
    if 'google.colab' in sys.modules:
       # Install Sionna in Google Colab
       print("Installing Sionna and restarting the runtime. Please run the cell again.")
       os.system("pip install sionna")
       os.kill(os.getpid(), 5)
    else:
       raise e

import numpy as np
import h5py

config = sionna.phy.config
config.seed = 42 # Set seed for reproducible random number generation


# ## Simulation Parameters

# In[2]:


num_rx = 2
num_rx_ant = 2
num_tx = 1
num_tx_ant = 8
num_time_steps = 100
num_paths = 10


# ## Creating a Simple Dataset

# To illustrate how to load dataset, we will first create one.
# 
# The next cell creates a very small HDF5 file storing Gaussian distributed i.i.d. path coefficients and uniformly distributed i.i.d. path delays.

# In[3]:


# Number of examples in the dataset
dataset_size = 1000

# Random path coefficients
a_shape = [dataset_size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]
a = (config.np_rng.normal(size=a_shape) + 1j*config.np_rng.normal(size=a_shape))/np.sqrt(2)

# Random path delays
tau = config.np_rng.uniform(size=[dataset_size, num_rx, num_tx, num_paths])


# In[4]:


filename = 'my_dataset.h5'
hf = h5py.File(filename, 'w')
hf.create_dataset('a', data=a)
hf.create_dataset('tau', data=tau)
hf.close()


# ## Generators

# The first step to load a dataset is to create a [generator](https://wiki.python.org/moin/Generators).
# A generator is a callable object, i.e., a function or a class that implements the `__call__()` method, and that behaves like an iterator.
# 
# The next cell shows how to create a generator that parses an HDF5 file storing path coefficients and delays.
# Note that how the HDF5 file is parsed depends on its structure. The following generator is specific to the dataset previously created.
# 
# If you have another dataset, you will need to change the way it is parsed in the generator. The generator can also carry out any type of desired pre-processing of your data, e.g., normalization.

# In[5]:


class HD5CIRGen:
    def __init__(self, filename):
        self.filename = filename

    def __call__(self):
        with h5py.File(self.filename, 'r') as hf:
            for im in zip(hf["a"], hf["tau"]):
                a = im[0]
                tau = im[1]
                # One could do some preprocessing on the dataset here
                # ...
                yield im


# In[6]:


generator = HD5CIRGen(filename)


# We can use the generator to sample the first 5 items of the dataset:

# In[7]:


i = 0
for (a,tau) in generator():
    print(a.shape)
    print(tau.shape)
    i = i + 1
    if i == 5:
        break


# Let us create a channel model from this dataset:

# In[8]:


from sionna.phy.channel import CIRDataset

batch_size = 64 # The batch_size cannot be changed after the creation of the channel model
channel_model = CIRDataset(generator,
                           batch_size,
                           num_rx,
                           num_rx_ant,
                           num_tx,
                           num_tx_ant,
                           num_paths,
                           num_time_steps)


# We can now sample from this dataset in the same way as we would from a stochastic channel model:

# In[9]:


# Note that the arguments batch_size, num_time_steps, and smapling_frequency
# of the __call__ function are ignored as they are already specified by the dataset.
a, tau = channel_model()


# In[10]:


print(a.shape)
print(a.dtype)
print(tau.shape)
print(tau.dtype)


# ## Use the Channel Model for OFDM Transmissions
# 
# The following code demonstrates how you can use the channel model to generate channel frequency responses that can be used for the simulation of communication system based on OFDM.

# In[11]:


# Create an OFDM resource grid
# Each time step is assumed to correspond to one OFDM symbol over which it is constant.
resource_grid = sionna.phy.ofdm.ResourceGrid(
                                num_ofdm_symbols=num_time_steps,
                                fft_size=76,
                                subcarrier_spacing=15e3,
                                num_tx=num_tx,
                                num_streams_per_tx=num_tx_ant)


# In[12]:


ofdm_channel = sionna.phy.channel.GenerateOFDMChannel(channel_model, resource_grid)


# In[13]:


# Generate a batch of frequency responses
# Shape: [batch size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm_symbols, num_subcarriers]
h_freq = ofdm_channel()
print(h_freq.shape)


# In[14]:


# Delete dataset
get_ipython().run_line_magic('rm', 'my_dataset.h5')

