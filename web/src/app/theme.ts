/**
 * The board's look: the only visual choices made in TypeScript. Colours, fonts and sizes
 * live in styles/tokens.css; this names the board's CSS class and the assets it draws.
 */
import { BORDER_TYPE } from "cm-chessboard";
import markersUrl from "cm-chessboard/assets/extensions/markers/markers.svg?url";
import piecesUrl from "cm-chessboard/assets/pieces/standard.svg?url";

export const BOARD_STYLE = {
  cssClass: "chessnet",
  borderType: BORDER_TYPE.none,
  pieces: { file: piecesUrl },
  animationDuration: 180,
};

export const MARKERS_SPRITE = markersUrl;
