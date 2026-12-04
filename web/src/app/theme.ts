/**
 * The board's look: the only visual choices made in TypeScript. Colours, fonts and sizes
 * live in styles/tokens.css and board.css; this names the board's CSS class, the assets it
 * draws (pieces, markers, the arrow head) and the marker kinds the stylesheet colours.
 */
import { BORDER_TYPE } from "cm-chessboard";
import piecesUrl from "cm-chessboard/assets/pieces/standard.svg?url";
import arrowsUrl from "./board/arrows.svg?url";
import markersUrl from "./board/markers.svg?url";

export const BOARD_STYLE = {
  cssClass: "chessnet",
  borderType: BORDER_TYPE.none,
  showCoordinates: false, // drawn outside the board by the page (index.html, main.ts)
  pieces: { file: piecesUrl },
  animationDuration: 180,
};

export const PIECES_SPRITE = piecesUrl;
export const MARKERS_SPRITE = markersUrl;
export const ARROWS_SPRITE = arrowsUrl;
export const ARROW_HEAD = "arrowHead";

/** Marker kinds: a class for board.css and a shape from the markers sprite. */
export const MARKERS = {
  lastMove: { class: "marker-last", slice: "markerSquare" },
  check: { class: "marker-check", slice: "markerSquare" },
  checkFrame: { class: "marker-check-frame", slice: "markerCheck" },
  selected: { class: "marker-selected", slice: "markerSquare" },
} as const;

/** The engine's planned move. */
export const ENGINE_ARROW = { class: "arrow-engine" } as const;
