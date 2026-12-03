# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?= -W --keep-going
SPHINXBUILD   ?= uv run --locked --group docs --extra extra sphinx-build
SOURCEDIR     = source
BUILDDIR      = build
SPHINXPROJ    = Scarf

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help execute Makefile

# Runs the named tutorials on Modal, each in its own container, and replaces
# the notebooks that ran without errors. The html build runs no notebook.
#   make execute PAGES="cell_cycle mnist" MODAL_ENVIRONMENT=your_environment
execute:
	$(if $(strip $(PAGES)),,$(error PAGES is required; name the tutorials to execute))
	$(if $(strip $(MODAL_ENVIRONMENT)),,$(error MODAL_ENVIRONMENT is required))
	@cd .. && uvx modal run --env "$(MODAL_ENVIRONMENT)" -m docs.modal_docs --pages "$(strip $(PAGES))"

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
