use std::process::Command;

#[test]
fn help_shows_environment_names_without_credentials() {
    for flag in ["-h", "--help"] {
        let output = Command::new(env!("CARGO_BIN_EXE_yt-transcript"))
            .arg(flag)
            .env("TOGETHER_API_KEY", "dummy-together-secret")
            .env("HF_TOKEN", "dummy-hf-secret")
            .output()
            .unwrap();
        assert!(output.status.success());
        let help = String::from_utf8(output.stdout).unwrap();
        assert!(help.contains("TOGETHER_API_KEY"));
        assert!(help.contains("HF_TOKEN"));
        for secret in ["dummy-together-secret", "dummy-hf-secret"] {
            assert!(!help.contains(secret));
            assert!(!String::from_utf8_lossy(&output.stderr).contains(secret));
        }
    }
}
