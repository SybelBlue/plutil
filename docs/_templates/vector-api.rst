{% extends "autosummary/module.rst" %}

   {% block functions %}
   .. rubric:: Functions

   .. autosummary::
   {% for item in vector_functions %}
      {{ item }}
   {%- endfor %}
   {% endblock %}
