from docutils import nodes
from sphinx import addnodes

project = "Spinning Up in Deep Learning"
author = "AUB Frontier AI Fellows"
copyright = f"2026, {author}"

github_user = "Moe-Zbeeb"
github_repo = "spinningup-dl"

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
root_doc = "index"
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = [
    "amsmath",
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
]
myst_heading_anchors = 3

mathjax4_config = {
    "tex": {
        "macros": {
            "R": r"\mathbb{R}",
            "E": r"\mathop{\mathbb{E}}",
            "L": r"\mathcal{L}",
            "argmax": r"\mathop{\mathrm{arg\,max}}",
            "argmin": r"\mathop{\mathrm{arg\,min}}",
        }
    }
}

html_theme = "basic"
html_logo = "_static/img/logo.svg"
html_title = project
html_static_path = ["_static"]
html_css_files = ["css/modify.css"]
html_favicon = "_static/img/icon.svg"
html_baseurl = f"https://zbib.net/{github_repo}/"
html_show_sourcelink = False
html_copy_source = False
html_scaled_image_link = False
html_context = {
    "author": author,
    "github_user": github_user,
    "github_repo": github_repo,
    "github_version": "main",
    "conf_py_path": "/docs/",
}

pygments_style = "default"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True


def guide_navigation(app, pagename, templatename, context, doctree):
    if pagename != root_doc:
        return

    groups = []
    for tree in app.env.master_doctree.findall(addnodes.toctree):
        pages = []
        for label, path in tree["entries"]:
            title = label or app.env.titles[path].astext()
            if path.startswith("intro/"):
                title = title.partition(": ")[2] or title
            pages.append({"path": path, "title": title})
        groups.append({"name": tree["caption"], "pages": pages})
    context["guide_groups"] = groups
    paragraphs = (node.astext() for node in doctree.findall(nodes.paragraph) if isinstance(node.parent, nodes.section))
    context["guide_description"] = next(paragraphs, "")


def setup(app):
    app.connect("html-page-context", guide_navigation)
