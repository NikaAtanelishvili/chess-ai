/** The About page: the app's styles and theme. */
import "./styles/tokens.css";
import "./styles/app.css";
import { markFramed } from "./framed.ts";
import licensesUrl from "./licenses.txt?url";

markFramed();

const theme = (() => {
  try {
    return window.localStorage.getItem("chessnet.theme");
  } catch {
    return null;
  }
})();
if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;

(document.getElementById("licenses") as HTMLAnchorElement).href = licensesUrl;
