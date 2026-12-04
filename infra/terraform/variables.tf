variable "github_owner" {
  description = "GitHub account or organization owning the public SpeakOn repositories."
  type        = string
  default     = "Celio1878"
}

variable "enable_free_cloud" {
  description = "Gate for strictly-free optional cloud tier resources (off by default for local-first mode)."
  type        = bool
  default     = false
}
