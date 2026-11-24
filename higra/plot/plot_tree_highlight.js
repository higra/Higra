/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

/*
 * Hover highlight of the 3D partition trees drawn by plot_partition_tree_3d.
 *
 * Run in the page displaying the figure (passed to Plotly as post_script): on hover, it
 * computes the descendants of the hovered node (parents are after their children), then
 * draws the contour of their pixels and copies their drawn branches into the highlight
 * traces, and colors their markers.
 *
 * Placeholders replaced before use:
 * - {plot_id}: identifier of the figure div, replaced by Plotly;
 * - __DATA__: JSON data of the tree and of the traces, replaced by _add_highlight_3d.
 */
(function () {
    var gd = document.getElementById("{plot_id}");
    var D = __DATA__;
    var n = D.parents.length, numLeaves = D.numLeaves, current = -1;

    function descendants(node) {
        var inside = new Uint8Array(n);
        if (node < 0) return inside;
        inside[node] = 1;
        for (var i = node - 1; i >= 0; i--) inside[i] = inside[D.parents[i]];
        return inside;
    }

    function regionContour(inside) {
        var w = D.width, h = Math.ceil(numLeaves / w), z = D.imageZ;
        var xs = [], ys = [], zs = [];
        function edge(x0, y0, x1, y1) {
            xs.push(x0, x1, NaN); ys.push(y0, y1, NaN); zs.push(z, z, NaN);
        }
        for (var i = 0; i < numLeaves; i++) {
            if (!inside[i]) continue;
            var c = i % w, r = Math.floor(i / w), x = c, y = h - 1 - r;
            if (r === 0 || !inside[i - w]) edge(x - .5, y + .5, x + .5, y + .5);
            if (i + w >= numLeaves || !inside[i + w]) edge(x - .5, y - .5, x + .5, y - .5);
            if (c === 0 || !inside[i - 1]) edge(x - .5, y - .5, x - .5, y + .5);
            if (c === w - 1 || !inside[i + 1]) edge(x + .5, y - .5, x + .5, y + .5);
        }
        return [xs, ys, zs];
    }

    function subtreeBranches(inside, node) {
        var p = D.branches, xs = [], ys = [], zs = [];
        for (var c = 0; c < node; c++) {
            // skip the branches that are not drawn (null: NaN in the JSON data)
            if (!inside[c] || p[9 * c] === null || p[9 * c + 6] === null) continue;
            for (var k = 0; k < 3; k++) {
                var j = 3 * (3 * c + k);
                xs.push(p[j]); ys.push(p[j + 1]); zs.push(p[j + 2]);
            }
            xs.push(NaN); ys.push(NaN); zs.push(NaN);
        }
        return [xs, ys, zs];
    }

    function markerColors(inside, t) {
        return t.ids.map(function (id, i) {
            if (inside[id]) return D.color;
            return typeof t.colors === "string" ? t.colors : t.colors[i];
        });
    }

    function update(node) {
        var inside = descendants(node), traces = [], lines = [];
        var xs = [], ys = [], zs = [];
        if (D.regionTrace >= 0) {
            traces.push(D.regionTrace); lines.push(regionContour(inside));
        }
        if (D.subtreeTrace >= 0) {
            traces.push(D.subtreeTrace); lines.push(subtreeBranches(inside, node));
        }
        lines.forEach(function (l) {
            // A 3D line trace must never be empty: emptying it breaks the WebGL rendering
            if (l[0].length === 0) l = [[NaN], [NaN], [NaN]];
            xs.push(l[0]); ys.push(l[1]); zs.push(l[2]);
        });
        Plotly.restyle(gd, {x: xs, y: ys, z: zs}, traces);
        if (D.subtreeTrace >= 0) {
            Plotly.restyle(gd, {"marker.color": D.nodeTraces.map(function (t) {
                return markerColors(inside, t);
            })}, D.nodeTraces.map(function (t) { return t.trace; }));
        }
    }

    gd.on("plotly_hover", function (event) {
        var point = event.points[0], node = -1;
        D.nodeTraces.forEach(function (t) {
            if (t.trace === point.curveNumber) node = t.ids[point.pointNumber];
        });
        if (!(node >= 0)) return;  // not a node (or an unknown point)
        if (node !== current) { current = node; update(node); }
    });
    gd.on("plotly_unhover", function () {
        if (current >= 0) { current = -1; update(-1); }
    });
})();
