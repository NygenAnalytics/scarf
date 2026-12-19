import matplotlib

# Tests never open windows, whatever display the machine has.
matplotlib.use("Agg")

from .fixtures_downloader import *
from .fixtures_readers import *
from .fixtures_datastore import *

