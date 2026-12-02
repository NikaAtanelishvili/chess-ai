/** The About page: the app's styles and theme. */
import "./style.css";

const theme = (() => {
  try {
    return window.localStorage.getItem("chessnet.theme");
  } catch {
    return null;
  }
})();
if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
