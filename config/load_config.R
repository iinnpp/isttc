# Source this file from the repository root before reading research data.
config_file_path <- file.path(getwd(), "config", "config.yaml")

get_path <- function(dataset, key, ..., config_file = config_file_path, override = NULL) {
  if (!file.exists(config_file)) {
    stop("Missing ", config_file, ". Copy config/config.example.yaml to ",
         "config/config.yaml and edit the paths for this machine.")
  }
  config <- yaml::read_yaml(config_file, eval.expr = FALSE)
  if (!is.list(config) || !is.list(config[[dataset]]) || is.null(config[[dataset]])) {
    stop("Missing dataset '", dataset, "' in ", config_file)
  }
  section <- config[[dataset]]
  if (!is.null(override) && override %in% names(section)) {
    key <- override
  }
  root <- section[[key]]
  absolute <- if (.Platform$OS.type == "windows") "^([A-Za-z]:/|//)" else "^/"
  if (!is.character(root) || length(root) != 1L || is.na(root) ||
      !grepl(absolute, chartr("\\", "/", root))) {
    stop("Expected an absolute path for '", dataset, ".", key, "' in ", config_file)
  }
  root <- chartr("\\", "/", root)
  if (!grepl("^([A-Za-z]:)?/$", root)) {
    root <- sub("/+$", "", root)
  }
  file.path(root, ...)
}

results_file <- function(dataset, ..., override = "statistics") {
  get_path(dataset, "results", ..., override = override)
}
