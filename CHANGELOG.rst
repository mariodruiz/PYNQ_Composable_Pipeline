PYNQ Composable Overlays ChangeLog
----------------------------------

Added
.....

1.2.0 (unreleased)
~~~~~~~~~~~~~~~~~~

* Align with PYNQ v4.0: pynq 4.0 or later and Python 3.10 or later are
  required
* Support for the AUP-ZU3, work in progress
* Remove support for PYNQ-Z1 and PYNQ-Z2 (Zynq-7000) and PYNQ-ZU
* Remove HDMI video paths, ``VSource.HDMI`` and ``VSink.HDMI``
* ``VideoStream`` and ``PipelineApp`` default to ``VSource.OpenCV`` and
  ``VSink.DP``
* Notebooks use DisplayPort, the former KV260 notebooks are the default ones
* Fixes in IP register packing, pipeline handling and the parser cache

1.1.0
~~~~~

* Move to Vivado 2022.1
* Support for Block Design Containers
* Enhance handling of IP within the DFX regions
* Fixes in the video handling class
* Enhance ``DifferenceGaussians`` app
* New ``EdgeDetect`` app
* Copy button on RTD
* Replace ``pi`` with ``mi`` for manager interface
* Replace ``ci`` with ``si`` for subordinate interface
* Replace terminology with Manger and Subordinate
* Replace ``loadIP`` with ``load``
* Include attribute ``.control`` to enable/disable the pipeline control logic
* Replace ``xvF2d`` with ``XvF2d`` and ``xvLut`` with ``XvLut``

1.0.2
~~~~~

Do not register overlay when the overlay is not available for download

1.0.0
~~~~~
Added
.....

* Update package name to ``pynq_composable``
* Composable logic must be inside a hierarchy, to leverage pynq ``DefaultHierarchy`` API
* Cache dictionaries to speedup run time, up to 50x
* Allow for offline automatic hardware discovery, caching dict
* Created ``VideoStream`` metaClass to handle all combination of video sources and sinks
* Video resolution is stored in ``/tmp/resolution.json`` to automatically configure video IP
* Support for pure stream IP
* Python code improvements
* Support for Kria KV260 Vision Started Kit
* Support for the PYNQ-Z1 with the same overlay as PYNQ-Z2
* Default paths concept
* Initial pytest support and code linting in a workflow
* Read The Docs documentation
* Contributing guidelines
* Support for python ``3.8`` and ``3.9``

Removed
.......

* Deprecated ``_debug_switch`` method. Use the AXI4-Stream Switch driver
* Deprecated support for python ``3.6`` and ``3.7``

0.9.0
~~~~~

First version