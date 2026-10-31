LATEX := pdflatex -interaction=nonstopmode

all: linalg_1col.pdf

linalg_1col.pdf: linalg_1col.tex
	touch gfdl.tex   # stub — this checkout lacks the GFDL appendix
	-$(LATEX) $<   # exit code 1 is expected: figure files are missing here
	-makeindex linalg_1col.idx
	-$(LATEX) $<
	-$(LATEX) $<   # last pass picks up index page numbers in TOC/backrefs
	@test -e $@ || (echo "build failed — see log"; exit 1)

clean:
	rm -f *.aux *.log *.out *.toc *.idx *.ind *.ilg linalg_1col.pdf
