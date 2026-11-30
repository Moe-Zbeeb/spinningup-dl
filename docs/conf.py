project = "Spinning Up in Deep Learning"
author = "AUB Frontier AI Fellows"
copyright = "2026, AUB Frontier AI Fellows"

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

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "logo_only": True,
}
html_logo = "_static/img/logo.png"
html_title = project
html_static_path = ["_static"]
html_css_files = ["css/modify.css"]
html_favicon = "_static/img/aub-faf-icon.png"
html_baseurl = f"https://{github_user.lower()}.github.io/{github_repo}/"
html_show_sourcelink = False
html_copy_source = False
html_scaled_image_link = False
html_context = {
    "display_github": True,
    "github_user": github_user,
    "github_repo": github_repo,
    "github_version": "main",
    "conf_py_path": "/docs/",
}

pygments_style = "default"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
