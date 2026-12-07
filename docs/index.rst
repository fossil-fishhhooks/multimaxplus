multimaxplus
============

Multimaxplus extends `mumax⁺ <https://github.com/mumax/plus>`_ with multi-GPU
micromagnetic simulations and time-solver optimizations. It uses the same
``mumaxplus`` Python package and API.

Single-GPU execution is the default. Multi-GPU execution targets one Linux
server, with two-GPU testing on A100 SXM hardware. Checked demag prediction
is optional; exact demag remains the default.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   install
   running
   configuration
   validation
   development

.. toctree::
   :maxdepth: 2
   :caption: Reference and examples

   api
   tutorial
   examples
   class_diagrams

mumax⁺ is developed by the DyNaMat group at Ghent University. Please cite
`mumax+: extensible GPU-accelerated micromagnetics and beyond
<https://www.nature.com/articles/s41524-025-01893-y>`_ when using the simulator.

For fork-specific questions and bug reports, use the
`multimaxplus issue tracker <https://github.com/fossil-fishhhooks/multimaxplus/issues>`_.
