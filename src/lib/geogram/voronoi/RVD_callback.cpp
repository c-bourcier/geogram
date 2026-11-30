/*
 *  Copyright (c) 2000-2022 Inria
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *  this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *  this list of conditions and the following disclaimer in the documentation
 *  and/or other materials provided with the distribution.
 *  * Neither the name of the ALICE Project-Team nor the names of its
 *  contributors may be used to endorse or promote products derived from this
 *  software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *  Contact: Bruno Levy
 *
 *     https://www.inria.fr/fr/bruno-levy
 *
 *     Inria,
 *     Domaine de Voluceau,
 *     78150 Le Chesnay - Rocquencourt
 *     FRANCE
 *
 */


#include <geogram/voronoi/RVD_callback.h>
#include <geogram/voronoi/RVD_mesh_builder.h>
#include <geogram/voronoi/generic_RVD_cell.h>
#include <geogram/mesh/mesh_geometry.h>
#include <geogram/mesh/mesh_io.h>
#include <geogram/basic/argused.h>

#include <algorithm>
#include <utility>
#include <cmath>

namespace {
    using namespace GEO;

    /** Region index of the facets that are not on a Voronoi facet */
    const index_t RVD_NONE = index_t(-1);

    /** Marks an unused slot */
    const index_t RVD_UNSET = index_t(-2);

    /**
     * \brief Gets the 3d point of a vertex stored in a flat array.
     * \param[in] xyz the coordinates, \p dim values per vertex
     * \param[in] dim number of coordinates per vertex
     * \param[in] v the vertex
     */
    inline vec3 flat_point3(
        const vector<double>& xyz, index_t dim, index_t v
    ) {
        const double* p = &xyz[index_t(dim * v)];
        return vec3(p[0], p[1], p[2]);
    }

    /**
     * \brief Computes the normal to a polygon (Newell's method).
     * \details The normal is oriented so that the polygon is counter-clockwise
     *  when seen from its tip. Its length is twice the area of the polygon.
     * \param[in] P the vertices of the polygon
     * \return the normal vector (not normalized)
     */
    vec3 newell_normal(const vector<vec3>& P) {
        vec3 N(0.0, 0.0, 0.0);
        const index_t n = index_t(P.size());
        for(index_t i = 0; i < n; ++i) {
            const vec3& p = P[i];
            const vec3& q = P[(i + 1) % n];
            N.x += (p.y - q.y) * (p.z + q.z);
            N.y += (p.z - q.z) * (p.x + q.x);
            N.z += (p.x - q.x) * (p.y + q.y);
        }
        return N;
    }

    /**
     * \brief Computes the angle between two vectors.
     * \return the angle in radians, in [0,pi]. Zero if one of the vectors
     *  is null.
     */
    double angle_between(const vec3& a, const vec3& b) {
        return ::atan2(length(cross(a, b)), dot(a, b));
    }

    /**
     * \brief Gets the key used to order the vertices of a facet.
     * \param[in] vertex_gid a pointer to the global id of each vertex,
     *  or nullptr to use the vertex indices
     * \param[in] v the index of a vertex
     * \return the global id of \p v if \p vertex_gid is not null,
     *  \p v otherwise
     */
    inline index_t vertex_key(const vector<index_t>* vertex_gid, index_t v) {
        return (vertex_gid != nullptr) ? (*vertex_gid)[v] : v;
    }

    /**
     * \brief Gets a canonical 2d polygon that represents a mesh facet.
     * \details The vertices are rotated and (if need be) reversed so that
     *  the polygon starts at the vertex that has the smallest global id, and
     *  goes towards its neighbor that has the smallest global id. Two facets
     *  that are shared by two adjacent polyhedra (and thus traversed in
     *  opposite directions) then give the same polygon. The 2d frame is
     *  computed from the canonical polygon, such that the polygon is
     *  counter-clockwise.
     * \param[in] mesh a const reference to the mesh
     * \param[in] f the facet
     * \param[in] vertex_gid a pointer to the global id of each vertex of
     *  \p mesh, or nullptr to use the vertex indices
     * \param[out] P the vertices of the polygon in the 2d frame
     * \param[out] P_ind the indices of the vertices in \p mesh
     * \param[out] reversed true if the canonical polygon is traversed
     *  in the opposite direction than the facet
     */
    void get_mesh_polygon2d(
        const Mesh& mesh,
        index_t f,
        const vector<index_t>* vertex_gid,
        vector<vec2>& P,
        vector<index_t>& P_ind,
        bool& reversed
    ) {
        const index_t n = mesh.facets.nb_vertices(f);
        vector<index_t> L(n);
        for(index_t i = 0; i < n; ++i) {
            L[i] = mesh.facets.vertex(f, i);
        }
        index_t s = 0;
        for(index_t i = 1; i < n; ++i) {
            if(vertex_key(vertex_gid, L[i]) < vertex_key(vertex_gid, L[s])) {
                s = i;
            }
        }
        index_t next = L[(s + 1) % n];
        index_t prev = L[(s + n - 1) % n];
        reversed = (
            vertex_key(vertex_gid, prev) < vertex_key(vertex_gid, next)
        );

        P.resize(n);
        P_ind.resize(n);
        vector<vec3> P3(n);
        vec3 C(0.0, 0.0, 0.0);
        for(index_t i = 0; i < n; ++i) {
            P_ind[i] = reversed ? L[(s + n - i) % n] : L[(s + i) % n];
            P3[i] = vec3(mesh.vertices.point_ptr(P_ind[i]));
            C += P3[i];
        }
        C = (1.0 / double(n)) * C;

        vec3 N = newell_normal(P3);
        if(length(N) == 0.0) {
            // Degenerate facet: all points are mapped to zero, it will be
            // considered as convex and left as is.
            for(index_t i = 0; i < n; ++i) {
                P[i] = vec2(0.0, 0.0);
            }
            return;
        }
        vec3 Z = normalize(N);
        vec3 X = Geom::perpendicular(Z);
        vec3 Y = cross(Z, X);
        for(index_t i = 0; i < n; ++i) {
            vec3 W = P3[i] - C;
            P[i] = vec2(dot(W, X), dot(W, Y));
        }
    }

    /**
     * \brief Evaluates the score of a triangle in a closed polygon.
     * \param[in] pts the closed polygon
     * \param[in] i , j , k the three vertices of the triangle
     * \retval 1024 if a concave angle was encountered or if the proposed
     *    triangle contains one of the points.
     * \retval the maximum angle of the proposed triangle otherwise.
     */
    double triangle_cost(
        const vector<vec2>& pts, index_t i, index_t j, index_t k
    ) {
        vec2 C[3] = { pts[i], pts[j], pts[k] };
        double m = 0;
        for(index_t v = 0; v < 3; ++v) {
            // note that angle is not the angle inside the triangle,
            // but its complement
            // angle variable has the "direction" information, thus it
            // is negative for concave angles (right turn) and positive
            // for convex angles (left turn)
            double angle = atan2(
                det(
                    C[(v + 1) % 3] - C[(v + 0) % 3],
                    C[(v + 2) % 3] - C[(v + 1) % 3]
                ),
                dot(
                    C[(v + 1) % 3] - C[(v + 0) % 3],
                    C[(v + 2) % 3] - C[(v + 1) % 3]
                )
            );
            if (angle <= 0) return 1024.;
            m = std::max(m, M_PI - angle);
        }

        for(index_t other = 0; other < pts.size(); ++other) {
            if (other == i || other == j || other == k) {
                continue;
            }
            const vec2& P = pts[other];
            bool inside = true;
            for(index_t l = 0; l < 3; ++l) {
                inside = inside && (det(C[(l + 1) % 3] - C[l], P - C[l]) > 0);
            }
            if (inside) {
                return 1024.0;
            }
        }
        return m;
    }

    /**
     * \brief Triangulates a (possibly non-convex) polygon.
     * \details The result only depends on the order of the vertices of the
     *  polygon: the ties between triangulations of (almost) equal cost are
     *  always broken in favor of the first candidate, so that the rounding
     *  errors on the coordinates cannot change the result. Combined with a
     *  canonical order of the vertices, two polyhedra that share a facet get
     *  the same triangulation.
     * \note The algorithm is in O(n^4) (bad but good enough for now).
     * \param[in] pts the polygon, counter-clockwise
     * \param[out] triangles the indices of the triangles vertices
     * \retval true on success
     * \retval false otherwise
     */
    bool triangulate_polygon(
        const vector<vec2>& pts, vector<index_t>& triangles
    ) {
        triangles.resize(0);
        index_t n = pts.size();
        geo_assert(n >= 3);

        if (n == 3) {
            for(index_t v = 0; v < 3; ++v) {
                triangles.push_back(v);
            }
            return true;
        }

        // we store in this table results of subproblems
        // table[i*n + j] stores the triangulation cost for points from i to j
        // the entry table[0*n + n-1] has the final result.
        vector<double> table(n*n, 0.);

        // this table stores triangle indices:
        //  for each subproblem (i,j) we have table[i*n + j]==k,
        //    i.e. the triangle is (i,k,j)
        vector<index_t> tri(n*n, index_t(-1));

        // costs that differ by less than this are considered as equal
        const double tie_tolerance = 1e-9;

        // note that the table is filled in diagonals;
        // elements below main diagonal are not used at all
        for (index_t pbsize = 2; pbsize < n; pbsize++) {
            for (index_t i = 0, j = pbsize; j < n; i++, j++) {
                // recall that we are testing triangle (i,k,j)
                // which splits the problem (i,j) into
                // two smaller subproblems (i,k) and (k,j)

                double minv = 1e20;

                index_t mink = index_t(-1);

                for (index_t k = i + 1; k < j; k++) {

                    double val =
                        table[i*n + k] + table[k*n + j] +
                        triangle_cost(pts, i, k, j);

                    if (mink != index_t(-1) && val > minv - tie_tolerance) {
                        continue;
                    }
                    minv = val;
                    mink = k;
                }
                geo_assert(mink!=index_t(-1));
                table[i*n + j] = minv;
                tri[i*n + j] = mink;
            }
        }

        vector<index_t> Q(1, n - 1);
        for(index_t t = 0; t < Q.size(); ++t) {
            index_t idx = Q[t];

            index_t i = idx / n;
            index_t k = tri[idx];
            index_t j = idx % n;

            geo_assert(i!=index_t(-1) && k != index_t(-1) && j!=index_t(-1));

            triangles.push_back(i);
            triangles.push_back(k);
            triangles.push_back(j);

            if (k + 2 <= j) {
                Q.push_back(k*n + j);
            }
            if (i + 2 <= k) {
                Q.push_back(i*n + k);
            }
        }
        return table[n-1] < 1024.;
    }

    /**
     * \brief Tests whether a counter-clockwise 2d polygon is convex.
     * \details Vertices that are aligned with their neighbors (up to a
     *  relative tolerance) are considered as convex. This makes the result
     *  independent of the rounding errors on the coordinates, and thus the
     *  same for two polyhedra that share the polygon.
     * \param[in] P a const reference to the polygon.
     * \retval true if the polygon \p P is convex.
     * \retval false otherwise.
     */
    bool polygon_is_convex(const vector<vec2>& P) {
        const double eps = 1e-9;
        const index_t n = index_t(P.size());
        for(index_t i = 0; i < n; ++i) {
            vec2 e1 = P[(i + 1) % n] - P[i];
            vec2 e2 = P[(i + 2) % n] - P[(i + 1) % n];
            if(det(e1, e2) < -eps * length(e1) * length(e2)) {
                return false;
            }
        }
        return true;
    }

    /**
     * \brief Tesselates the non-convex facets of a mesh.
     * \details The tessellation of a facet only depends on its vertices (and
     *  not on the order in which they are listed nor on the orientation of the
     *  facet), thus two adjacent polyhedra tessellate their shared facet
     *  in the same way.
     * \param[in,out] mesh a pointer to the mesh.
     * \param[in] vertex_gid a pointer to the unique id of each vertex of the
     *  mesh, or nullptr to use the indices of the vertices.
     */
    void tessellate_non_convex_facets(
        Mesh* mesh, const vector<index_t>* vertex_gid
    ) {
        if(vertex_gid != nullptr && vertex_gid->size() != mesh->vertices.nb()) {
            vertex_gid = nullptr;
        }
        vector<index_t> to_delete;
        vector<vec2> P;
        vector<index_t> P_ind;
        vector<index_t> P_tri;
        index_t nf = mesh->facets.nb();
        for(index_t f = 0; f < nf; ++f) {
            if(mesh->facets.nb_vertices(f) < 4) {
                continue;
            }
            bool reversed = false;
            get_mesh_polygon2d(*mesh, f, vertex_gid, P, P_ind, reversed);
            if(!polygon_is_convex(P)) {
                if(triangulate_polygon(P, P_tri)) {
                    to_delete.resize(mesh->facets.nb(),0);
                    to_delete[f] = 1;
                    for(index_t t = 0; t < P_tri.size()/3; ++t) {
                        index_t a = P_tri[3*t];
                        index_t b = P_tri[3*t+1];
                        index_t c = P_tri[3*t+2];
                        if(reversed) {
                            std::swap(b, c);
                        }
                        index_t newf = mesh->facets.create_triangle(
                            P_ind[a], P_ind[b], P_ind[c]
                        );
                        mesh->facets.attributes().copy_item(newf,f);
                    }
                } else {
                    Logger::warn("RVD")
                        << "Could not triangulate non-convex facet"
                        << std::endl;
                }
            }
        }
        if(to_delete.size() != 0) {
            to_delete.resize(mesh->facets.nb(), 0);
            mesh->facets.delete_elements(to_delete);
        }
    }
}


namespace GEO {

    /**
     * \brief Simplifies the facets of polyhedra, with global conformity.
     * \details For each polyhedron (a closed polygonal surface), the facets
     *  are grouped in regions: a region is a connected set of facets with the
     *  same facet_seed (i.e. a piece of a Voronoi facet), or a piece of the
     *  boundary (facet_seed = index_t(-1)), that can be split along the hard
     *  edges. Each region is replaced with a single polygon, that keeps only
     *  the vertices of its border that are "corners" (i.e. incident to at
     *  least three regions). The set of vertices that are kept is a property
     *  of the vertices (and not of each polyhedron): it is stored in a table
     *  indexed by unique vertex ids, shared by all the polyhedra.
     *  When a region cannot be replaced with a single polygon, it is left
     *  as is, and all the vertices of its border are marked as corners, in
     *  all the polyhedra. This is iterated until no new region fails.
     *  Since the border of a shared facet is the same for the two polyhedra
     *  that share it, and since the table of corners is shared, they take
     *  exactly the same decisions.
     *  The class can also be used for a single polyhedron.
     */
    class RVDSimplifier {
    public:
        /**
         * \brief A connected group of facets with the same region.
         */
        struct Region {
            Region() : seed(index_t(-1)), single_loop(false), failed(false) {
            }
            /** The facets of the region */
            vector<index_t> facets;
            /**
             * The vertices of the border. Ordered (same orientation as the
             * facets) if single_loop, else it is the set of vertices
             * incident to a border edge.
             */
            vector<index_t> border;
            /** The facet seed of the facets (index_t(-1) for the boundary) */
            index_t seed;
            /** True if the border is a single simple closed loop */
            bool single_loop;
            /** True if the region is kept as is */
            bool failed;
        };

        /**
         * \brief A buffered polyhedron.
         */
        struct Cell {
            Cell() :
                seed(index_t(-1)), simplex(index_t(-1)), dim(3) {
            }
            index_t seed;
            index_t simplex;
            index_t dim;
            /** Coordinates, dim values per vertex */
            vector<double> xyz;
            /** Symbolic vertices */
            vector<GEOGen::SymbolicVertex> sym;
            /** Unique id of each vertex */
            vector<index_t> gid;
            /** Facet f has the corners facet_ptr[f] ... facet_ptr[f+1]-1 */
            vector<index_t> facet_ptr;
            /** Vertex of each corner */
            vector<index_t> facet_vertex;
            vector<index_t> facet_seed;
            vector<index_t> facet_tet;
            /** True for the vertices that are corners (this polyhedron only) */
            vector<char> corner;
            vector<Region> regions;
        };

        RVDSimplifier() : current_(index_t(-1)) {
        }

        /**
         * \brief Removes all the buffered polyhedra.
         */
        void clear() {
            cells_.resize(0);
            corner_.resize(0);
            current_ = index_t(-1);
        }

        /**
         * \brief Gets the number of buffered polyhedra.
         */
        index_t nb_cells() const {
            return index_t(cells_.size());
        }

        /**
         * \brief Buffers a polyhedron and analyzes its facets.
         * \param[in] seed , simplex the (seed,tetrahedron) of the polyhedron
         * \param[in] mesh the mesh with the facets of the polyhedron
         * \param[in] vertex_sym the symbolic vertices of \p mesh
         * \param[in] facet_seed the facet seed attribute of \p mesh
         * \param[in] facet_tet the facet tet attribute of \p mesh
         * \param[in] vertex_gid the unique id of each vertex of \p mesh
         * \param[in] angle_threshold if non-zero, the boundary is simplified
         *  too (see RVDPolyhedronCallback::set_simplify_boundary_facets())
         */
        void add_cell(
            index_t seed, index_t simplex,
            Mesh& mesh,
            Attribute<GEOGen::SymbolicVertex>& vertex_sym,
            Attribute<index_t>& facet_seed,
            Attribute<index_t>& facet_tet,
            const vector<index_t>& vertex_gid,
            double angle_threshold
        ) {
            cells_.push_back(Cell());
            Cell& C = cells_.back();
            C.seed = seed;
            C.simplex = simplex;
            C.dim = mesh.vertices.dimension();
            const index_t nv = mesh.vertices.nb();
            const index_t nf = mesh.facets.nb();
            C.xyz.reserve(size_t(nv) * size_t(C.dim));
            for(index_t v = 0; v < nv; ++v) {
                const double* p = mesh.vertices.point_ptr(v);
                for(index_t d = 0; d < C.dim; ++d) {
                    C.xyz.push_back(p[d]);
                }
                C.sym.push_back(vertex_sym[v]);
                C.gid.push_back(
                    vertex_gid.size() == nv ? vertex_gid[v] : v
                );
            }
            C.facet_ptr.push_back(0);
            for(index_t f = 0; f < nf; ++f) {
                for(index_t lv = 0; lv < mesh.facets.nb_vertices(f); ++lv) {
                    C.facet_vertex.push_back(mesh.facets.vertex(f, lv));
                }
                C.facet_ptr.push_back(index_t(C.facet_vertex.size()));
                C.facet_seed.push_back(facet_seed[f]);
                C.facet_tet.push_back(facet_tet[f]);
            }
            analyze(C, angle_threshold);
        }

        /**
         * \brief Determines globally the vertices that are kept, and the
         *  regions that are simplified.
         * \details To be called after all the polyhedra were added, and
         *  before apply_current().
         */
        void resolve() {
            // Table of corners, indexed by unique vertex ids.
            index_t ng = 0;
            for(index_t c = 0; c < cells_.size(); ++c) {
                const Cell& C = cells_[c];
                for(index_t v = 0; v < C.gid.size(); ++v) {
                    ng = std::max(ng, C.gid[v] + 1);
                }
            }
            corner_.resize(0);
            corner_.resize(ng, 0);

            // The corners of each polyhedron are also corners of all the
            // polyhedra that share the vertex.
            for(index_t c = 0; c < cells_.size(); ++c) {
                const Cell& C = cells_[c];
                for(index_t v = 0; v < C.gid.size(); ++v) {
                    if(C.corner[v]) {
                        corner_[C.gid[v]] = 1;
                    }
                }
            }

            // Regions that cannot be a single polygon: keep all the
            // vertices of their border, everywhere.
            index_t nb_failed = 0;
            for(index_t c = 0; c < cells_.size(); ++c) {
                Cell& C = cells_[c];
                for(index_t r = 0; r < C.regions.size(); ++r) {
                    Region& R = C.regions[r];
                    if(!R.single_loop) {
                        R.failed = true;
                        ++nb_failed;
                        mark_border(C, R);
                    }
                }
            }

            // Regions with less than three corners: same thing. Marking more
            // vertices as corners never makes a region fail, but the regions
            // that fail are determined from the state of the table at the
            // beginning of each iteration (not while it is modified),
            // so that the two polyhedra that share a facet take the same
            // decision.
            std::vector< std::pair<index_t,index_t> > new_failures;
            for(;;) {
                new_failures.resize(0);
                for(index_t c = 0; c < cells_.size(); ++c) {
                    const Cell& C = cells_[c];
                    for(index_t r = 0; r < C.regions.size(); ++r) {
                        const Region& R = C.regions[r];
                        if(R.failed) {
                            continue;
                        }
                        index_t nb_corners = 0;
                        for(index_t i = 0; i < R.border.size(); ++i) {
                            if(corner_[C.gid[R.border[i]]]) {
                                ++nb_corners;
                            }
                        }
                        if(nb_corners < 3) {
                            new_failures.push_back(std::make_pair(c, r));
                        }
                    }
                }
                if(new_failures.empty()) {
                    break;
                }
                for(index_t i = 0; i < new_failures.size(); ++i) {
                    Cell& C = cells_[new_failures[i].first];
                    Region& R = C.regions[new_failures[i].second];
                    R.failed = true;
                    ++nb_failed;
                    mark_border(C, R);
                }
            }

            if(nb_failed != 0) {
                Logger::out("Simplify")
                    << nb_failed << " region(s) cannot be merged in a "
                    << "single polygon, kept as is"
                    << std::endl;
            }
        }

        /**
         * \brief Selects the polyhedron that is processed by apply_current().
         */
        void set_current(index_t c) {
            current_ = c;
        }

        index_t seed(index_t c) const {
            return cells_[c].seed;
        }

        index_t simplex(index_t c) const {
            return cells_[c].simplex;
        }

        const vector<index_t>& gid(index_t c) const {
            return cells_[c].gid;
        }

        /**
         * \brief Frees the memory used by a buffered polyhedron.
         */
        void release_cell(index_t c) {
            cells_[c] = Cell();
        }

        /**
         * \brief Rebuilds the mesh of a buffered polyhedron.
         * \details The mesh is rebuilt exactly as it was when the polyhedron
         *  was added (same vertex and facet numbering).
         * \param[in] c the index of the polyhedron
         * \param[out] mesh an empty mesh
         * \param[out] vertex_sym , facet_seed , facet_tet the attributes of
         *  \p mesh
         */
        void restore_cell(
            index_t c,
            Mesh& mesh,
            Attribute<GEOGen::SymbolicVertex>& vertex_sym,
            Attribute<index_t>& facet_seed,
            Attribute<index_t>& facet_tet
        ) const {
            const Cell& C = cells_[c];
            const index_t nv = index_t(C.gid.size());
            const index_t nf = index_t(C.facet_ptr.size()) - 1;
            for(index_t v = 0; v < nv; ++v) {
                index_t new_v = mesh.vertices.create_vertex(
                    &C.xyz[index_t(v * C.dim)]
                );
                vertex_sym[new_v] = C.sym[v];
            }
            for(index_t f = 0; f < nf; ++f) {
                index_t nb = C.facet_ptr[f + 1] - C.facet_ptr[f];
                index_t new_f = mesh.facets.nb();
                mesh.facets.create_polygon(nb);
                for(index_t lv = 0; lv < nb; ++lv) {
                    mesh.facets.set_vertex(
                        new_f, lv, C.facet_vertex[C.facet_ptr[f] + lv]
                    );
                }
                facet_seed[new_f] = C.facet_seed[f];
                facet_tet[new_f] = C.facet_tet[f];
            }
        }

        /**
         * \brief Simplifies the facets of the current polyhedron.
         * \param[in,out] mesh the mesh of the current polyhedron, as given
         *  to add_cell() or rebuilt by restore_cell()
         * \param[in,out] facet_seed , facet_tet the facet attributes
         */
        void apply_current(
            Mesh& mesh,
            Attribute<index_t>& facet_seed,
            Attribute<index_t>& facet_tet
        ) {
            if(current_ >= cells_.size()) {
                return;
            }
            const Cell& C = cells_[current_];
            if(mesh.facets.nb() + 1 != C.facet_ptr.size()) {
                Logger::warn("Simplify")
                    << "Mesh was modified, cannot simplify"
                    << std::endl;
                return;
            }
            vector< vector<index_t> > polygons;
            vector<index_t> polygon_seed;
            vector<index_t> old_facets;
            build_polygons(C, polygons, polygon_seed, old_facets);
            if(polygons.empty()) {
                return;
            }
            vector<index_t> to_delete(mesh.facets.nb(), 0);
            for(index_t i = 0; i < old_facets.size(); ++i) {
                to_delete[old_facets[i]] = 1;
            }
            for(index_t p = 0; p < polygons.size(); ++p) {
                const vector<index_t>& P = polygons[p];
                index_t new_f = mesh.facets.nb();
                mesh.facets.create_polygon(index_t(P.size()));
                for(index_t i = 0; i < P.size(); ++i) {
                    mesh.facets.set_vertex(new_f, i, P[i]);
                }
                facet_seed[new_f] = polygon_seed[p];
                facet_tet[new_f] = index_t(-1);
            }
            to_delete.resize(mesh.facets.nb(), 0);
            mesh.facets.delete_elements(to_delete);
        }

        /**
         * \brief Computes the polygons that replace the regions of a
         *  polyhedron (pure function, does not modify the mesh).
         * \param[in] C the polyhedron
         * \param[out] polygons the new polygons, as lists of local vertices
         * \param[out] polygon_seed the facet seed of each new polygon
         * \param[out] old_facets the facets that are replaced
         */
        void build_polygons(
            const Cell& C,
            vector< vector<index_t> >& polygons,
            vector<index_t>& polygon_seed,
            vector<index_t>& old_facets
        ) const {
            polygons.resize(0);
            polygon_seed.resize(0);
            old_facets.resize(0);
            for(index_t r = 0; r < C.regions.size(); ++r) {
                const Region& R = C.regions[r];
                if(R.failed) {
                    continue;
                }
                vector<index_t> P;
                for(index_t i = 0; i < R.border.size(); ++i) {
                    if(corner_[C.gid[R.border[i]]]) {
                        P.push_back(R.border[i]);
                    }
                }
                if(P.size() < 3) {
                    // Cannot happen, see resolve()
                    continue;
                }
                polygons.push_back(P);
                polygon_seed.push_back(R.seed);
                for(index_t i = 0; i < R.facets.size(); ++i) {
                    old_facets.push_back(R.facets[i]);
                }
            }
        }

        /**
         * \brief Gets a buffered polyhedron.
         * \details Used for debugging and tests.
         */
        const Cell& cell(index_t c) const {
            return cells_[c];
        }

        /**
         * \brief Tests whether a vertex is a corner.
         * \details Meaningful after resolve().
         */
        bool is_corner(index_t gid) const {
            return corner_[gid] != 0;
        }

    private:
        /**
         * \brief Marks all the vertices of the border of a region as
         *  corners.
         */
        void mark_border(const Cell& C, const Region& R) {
            for(index_t i = 0; i < R.border.size(); ++i) {
                corner_[C.gid[R.border[i]]] = 1;
            }
        }

        /**
         * \brief Computes the facet adjacency of a polyhedron.
         * \details Equivalent to Mesh::facets::connect() (non-manifold edges
         *  are considered as borders).
         * \param[in] C the polyhedron
         * \param[out] adj for each corner, the adjacent facet, or
         *  index_t(-1)
         */
        static void compute_adjacency(
            const Cell& C, vector<index_t>& adj
        ) {
            struct DirectedEdge {
                index_t v1;
                index_t v2;
                index_t facet;
                index_t corner;
            };
            struct Less {
                bool operator()(
                    const DirectedEdge& a, const DirectedEdge& b
                ) const {
                    return (a.v1 < b.v1) || (a.v1 == b.v1 && a.v2 < b.v2);
                }
            };
            const index_t nf = index_t(C.facet_ptr.size()) - 1;
            const index_t nc = index_t(C.facet_vertex.size());
            adj.resize(0);
            adj.resize(nc, index_t(-1));
            std::vector<DirectedEdge> E;
            E.reserve(nc);
            for(index_t f = 0; f < nf; ++f) {
                const index_t n = C.facet_ptr[f + 1] - C.facet_ptr[f];
                for(index_t lv = 0; lv < n; ++lv) {
                    DirectedEdge e;
                    e.facet = f;
                    e.corner = C.facet_ptr[f] + lv;
                    e.v1 = C.facet_vertex[e.corner];
                    e.v2 = C.facet_vertex[C.facet_ptr[f] + (lv + 1) % n];
                    E.push_back(e);
                }
            }
            std::sort(E.begin(), E.end(), Less());
            for(index_t i = 0; i < E.size(); ++i) {
                const DirectedEdge& e = E[i];
                bool dup = (
                    (i > 0 && E[i-1].v1 == e.v1 && E[i-1].v2 == e.v2) ||
                    (i+1 < E.size() && E[i+1].v1 == e.v1 && E[i+1].v2 == e.v2)
                );
                if(dup) {
                    continue;
                }
                DirectedEdge probe;
                probe.v1 = e.v2;
                probe.v2 = e.v1;
                probe.facet = 0;
                probe.corner = 0;
                std::pair<
                    std::vector<DirectedEdge>::iterator,
                    std::vector<DirectedEdge>::iterator
                > range = std::equal_range(E.begin(), E.end(), probe, Less());
                if(range.second - range.first == 1) {
                    adj[e.corner] = range.first->facet;
                }
            }
        }

        /**
         * \brief Splits the boundary facets into regions, along hard edges.
         * \param[in] C the polyhedron
         * \param[in] adj the facet adjacency
         * \param[in,out] region the region of each facet. On entry the
         *  boundary facets have region index_t(-1). On exit they are
         *  assigned to new regions, that differ from the facet seeds.
         * \param[in] threshold (in degrees). Two adjacent boundary facets
         *  with normals that form an angle larger than the threshold
         *  are in different regions.
         */
        static void split_boundary_along_hard_edges(
            const Cell& C,
            const vector<index_t>& adj,
            vector<index_t>& region,
            double threshold
        ) {
            threshold *= (M_PI / 180.0);
            const index_t nf = index_t(C.facet_ptr.size()) - 1;
            index_t R = 0;
            for(index_t f = 0; f < nf; ++f) {
                if(region[f] != RVD_NONE) {
                    R = std::max(R, region[f] + 1);
                }
            }
            vector<vec3> normal(nf, vec3(0.0, 0.0, 0.0));
            for(index_t f = 0; f < nf; ++f) {
                if(region[f] == RVD_NONE) {
                    vector<vec3> P;
                    for(index_t c = C.facet_ptr[f]; c<C.facet_ptr[f+1]; ++c) {
                        P.push_back(
                            flat_point3(C.xyz, C.dim, C.facet_vertex[c])
                        );
                    }
                    normal[f] = newell_normal(P);
                }
            }
            vector<index_t> S;
            for(index_t f = 0; f < nf; ++f) {
                if(region[f] != RVD_NONE) {
                    continue;
                }
                region[f] = R;
                S.resize(0);
                S.push_back(f);
                while(!S.empty()) {
                    index_t f2 = S.back();
                    S.pop_back();
                    for(index_t c = C.facet_ptr[f2];
                        c < C.facet_ptr[f2 + 1]; ++c
                    ) {
                        index_t f3 = adj[c];
                        if(f3 == RVD_NONE || region[f3] != RVD_NONE) {
                            continue;
                        }
                        if(angle_between(normal[f2], normal[f3]) > threshold) {
                            continue;
                        }
                        region[f3] = R;
                        S.push_back(f3);
                    }
                }
                ++R;
            }
        }

        /**
         * \brief Analyzes the border of a region.
         * \param[in] edges the oriented edges of the border
         * \param[in,out] R the region, its border and single_loop members
         *  are set
         */
        static void analyze_border(
            const std::vector< std::pair<index_t,index_t> >& edges,
            Region& R
        ) {
            typedef std::pair<index_t,index_t> Edge;
            R.border.resize(0);
            R.single_loop = false;
            if(edges.empty()) {
                return;
            }
            std::vector<Edge> sorted(edges);
            std::sort(sorted.begin(), sorted.end());
            bool ok = true;
            for(index_t i = 1; i < sorted.size(); ++i) {
                if(sorted[i].first == sorted[i-1].first) {
                    // Two border edges leave the same vertex: non-manifold
                    ok = false;
                    break;
                }
            }
            if(ok) {
                const index_t start = sorted[0].first;
                index_t v = start;
                index_t count = 0;
                do {
                    std::vector<Edge>::const_iterator it = std::lower_bound(
                        sorted.begin(), sorted.end(),
                        Edge(v, index_t(0))
                    );
                    if(it == sorted.end() || it->first != v) {
                        ok = false;
                        break;
                    }
                    R.border.push_back(v);
                    v = it->second;
                    ++count;
                    if(count > sorted.size()) {
                        ok = false;
                        break;
                    }
                } while(v != start);
                // Else: multiple borders
                if(ok && count != sorted.size()) {
                    ok = false;
                }
            }
            if(ok) {
                R.single_loop = true;
            } else {
                R.border.resize(0);
                for(index_t i = 0; i < edges.size(); ++i) {
                    R.border.push_back(edges[i].first);
                    R.border.push_back(edges[i].second);
                }
                std::sort(R.border.begin(), R.border.end());
                R.border.erase(
                    std::unique(R.border.begin(), R.border.end()),
                    R.border.end()
                );
            }
        }

        /**
         * \brief Computes the regions and the corners of a polyhedron.
         * \param[in,out] C the polyhedron
         * \param[in] angle_threshold if zero, the boundary facets are
         *  kept as is.
         */
        static void analyze(Cell& C, double angle_threshold) {
            const bool keep_outer_region = (angle_threshold == 0.0);
            const index_t nf = index_t(C.facet_ptr.size()) - 1;
            const index_t nv = index_t(C.gid.size());

            vector<index_t> adj;
            compute_adjacency(C, adj);

            vector<index_t> region(C.facet_seed);
            if(!keep_outer_region) {
                split_boundary_along_hard_edges(
                    C, adj, region, angle_threshold
                );
            }

            // Corners: vertices incident to 3 regions or more
            C.corner.resize(0);
            C.corner.resize(nv, 0);
            {
                vector<index_t> rgn1(nv, RVD_UNSET);
                vector<index_t> rgn2(nv, RVD_UNSET);
                for(index_t f = 0; f < nf; ++f) {
                    index_t r = region[f];
                    for(index_t c = C.facet_ptr[f]; c<C.facet_ptr[f+1]; ++c) {
                        index_t v = C.facet_vertex[c];
                        if(rgn1[v] == r || rgn2[v] == r) {
                            continue;
                        }
                        if(rgn1[v] == RVD_UNSET) {
                            rgn1[v] = r;
                        } else if(rgn2[v] == RVD_UNSET) {
                            rgn2[v] = r;
                        } else {
                            C.corner[v] = 1;
                        }
                    }
                }
                // Keep also the vertices adjacent to the (non-simplified)
                // outer region and to another region
                if(keep_outer_region) {
                    for(index_t v = 0; v < nv; ++v) {
                        bool has_outer = (
                            rgn1[v] == RVD_NONE || rgn2[v] == RVD_NONE
                        );
                        bool has_other = (
                            (rgn1[v] != RVD_NONE && rgn1[v] != RVD_UNSET) ||
                            (rgn2[v] != RVD_NONE && rgn2[v] != RVD_UNSET)
                        );
                        if(has_outer && has_other) {
                            C.corner[v] = 1;
                        }
                    }
                }
            }

            // Connected components of regions, and their borders
            vector<char> visited(nf, 0);
            vector<index_t> S;
            std::vector< std::pair<index_t,index_t> > border_edges;
            for(index_t f = 0; f < nf; ++f) {
                if(visited[f]) {
                    continue;
                }
                const index_t r = region[f];
                if(keep_outer_region && r == RVD_NONE) {
                    visited[f] = 1;
                    continue;
                }
                Region R;
                R.seed = C.facet_seed[f];
                border_edges.resize(0);
                S.resize(0);
                S.push_back(f);
                visited[f] = 1;
                while(!S.empty()) {
                    index_t f2 = S.back();
                    S.pop_back();
                    R.facets.push_back(f2);
                    const index_t n = C.facet_ptr[f2 + 1] - C.facet_ptr[f2];
                    for(index_t lv = 0; lv < n; ++lv) {
                        index_t c = C.facet_ptr[f2] + lv;
                        index_t f3 = adj[c];
                        if(f3 == RVD_NONE || region[f3] != r) {
                            border_edges.push_back(
                                std::make_pair(
                                    C.facet_vertex[c],
                                    C.facet_vertex[C.facet_ptr[f2]+(lv+1)%n]
                                )
                            );
                        } else if(!visited[f3]) {
                            visited[f3] = 1;
                            S.push_back(f3);
                        }
                    }
                }
                analyze_border(border_edges, R);
                C.regions.push_back(R);
            }
        }

    private:
        vector<Cell> cells_;
        /** Corner flag of each vertex, indexed by unique vertex id */
        vector<char> corner_;
        index_t current_;
    };

    /*********************************************************************/

    RVDCallback::RVDCallback() :
        seed_(index_t(-1)),
        simplex_(index_t(-1)),
        spinlocks_(nullptr) {
    }

    RVDCallback::~RVDCallback() {
    }

    void RVDCallback::begin() {
        seed_ = index_t(-1);
        simplex_ = index_t(-1);
    }

    void RVDCallback::end() {
    }

    /*********************************************************************/

    RVDPolygonCallback::RVDPolygonCallback() {
    }

    RVDPolygonCallback::~RVDPolygonCallback() {
    }

    void RVDPolygonCallback::operator() (
        index_t v,
        index_t t,
        const GEOGen::Polygon& C
    ) const {
        const_cast<RVDPolygonCallback*>(this)->seed_ = v;
        const_cast<RVDPolygonCallback*>(this)->simplex_ = t;
        geo_argused(C);
    }

    void RVDPolygonCallback::begin() {
    }

    void RVDPolygonCallback::end() {
    }

    /*********************************************************************/

    RVDPolyhedronCallback::RVDPolyhedronCallback() :
        facet_seed_(index_t(-1)),
        facet_tet_(index_t(-1)),
        last_seed_(index_t(-1)),
        simplify_internal_tet_facets_(false),
        simplify_voronoi_facets_(false),
        simplify_boundary_facets_(false),
        simplify_boundary_facets_angle_threshold_(0.0),
        tessellate_non_convex_facets_(false),
        conforming_simplification_(true),
        use_mesh_(false),
        facet_is_skipped_(false),
        vertex_map_(nullptr),
        conformity_vertex_map_(nullptr),
        simplifier_(nullptr)
    {
    }

    RVDPolyhedronCallback::~RVDPolyhedronCallback() {
        if(mesh_vertex_sym_.is_bound()) {
            mesh_vertex_sym_.unbind();
        }
        if(mesh_facet_seed_.is_bound()) {
            mesh_facet_seed_.unbind();
        }
        if(mesh_facet_tet_.is_bound()) {
            mesh_facet_tet_.unbind();
        }
        delete vertex_map_;
        vertex_map_ = nullptr;
        delete conformity_vertex_map_;
        conformity_vertex_map_ = nullptr;
        delete simplifier_;
        simplifier_ = nullptr;
    }

    void RVDPolyhedronCallback::set_use_mesh(bool x) {
        use_mesh_ = x;
        if(!mesh_vertex_sym_.is_bound()) {
            mesh_vertex_sym_.bind(mesh_.vertices.attributes(), "sym");
        }
        if(!mesh_facet_seed_.is_bound()) {
            mesh_facet_seed_.bind(mesh_.facets.attributes(),"seed");
        }
        if(!mesh_facet_tet_.is_bound()) {
            mesh_facet_tet_.bind(mesh_.facets.attributes(),"tet");
        }
    }

    /********************************************************************/

    void RVDPolyhedronCallback::begin_polyhedron(
        index_t seed, index_t tetrahedron
    ) {
        geo_argused(seed);
        geo_argused(tetrahedron);
    }

    void RVDPolyhedronCallback::begin_facet(
        index_t facet_seed, index_t facet_tet
    ) {
        geo_argused(facet_seed);
        geo_argused(facet_tet);
    }

    void RVDPolyhedronCallback::vertex(
        const double* geometry, const GEOGen::SymbolicVertex& symb
    ) {
        geo_argused(geometry);
        geo_argused(symb);
    }

    void RVDPolyhedronCallback::end_facet() {
    }

    void RVDPolyhedronCallback::end_polyhedron() {
    }

    /********************************************************************/

    void RVDPolyhedronCallback::begin_polyhedron_internal(
        index_t seed, index_t tetrahedron
    ) {
        last_seed_ = seed;
        seed_ = seed;
        simplex_ = tetrahedron;
        if(use_mesh_) {
            vertex_map_ = new RVDVertexMap;
            if(
                (simplify_voronoi_facets_ || tessellate_non_convex_facets_) &&
                conformity_vertex_map_ == nullptr
            ) {
                conformity_vertex_map_ = new RVDVertexMap;
            }
            if(simplify_voronoi_facets_ && simplifier_ == nullptr) {
                simplifier_ = new RVDSimplifier;
            }
            mesh_vertex_gid_.resize(0);
        } else {
            begin_polyhedron(seed, tetrahedron);
        }
    }

    void RVDPolyhedronCallback::begin_facet_internal(
        index_t facet_seed, index_t facet_tet
    ) {
        facet_seed_ = facet_seed;
        facet_tet_ = facet_tet;
        facet_is_skipped_ = (
            simplify_internal_tet_facets_ && (facet_tet != index_t(-1))
        );
        if(!facet_is_skipped_) {
            if(use_mesh_) {
            } else {
                begin_facet(facet_seed, facet_tet);
            }
        }
    }

    void RVDPolyhedronCallback::vertex_internal(
        const double* geometry, const GEOGen::SymbolicVertex& symb
    ) {
        if(!facet_is_skipped_) {
            if(use_mesh_) {
                index_t v = vertex_map_->find_or_create_vertex(seed(),symb);
                if(v >= mesh_.vertices.nb()) {
                    mesh_.vertices.create_vertex(geometry);
                    mesh_vertex_sym_[v] = symb;
                    // Unique id of the vertex, the same in all the polyhedra
                    // that share it.
                    if(conformity_vertex_map_ != nullptr) {
                        mesh_vertex_gid_.push_back(
                            conformity_vertex_map_->find_or_create_vertex(
                                seed(), symb
                            )
                        );
                    }
                }
                base_current_facet_.push_back(v);
            } else {
                vertex(geometry, symb);
            }
        }
    }

    void RVDPolyhedronCallback::end_facet_internal() {
        if(!facet_is_skipped_) {
            if(use_mesh_) {
                index_t f = mesh_.facets.nb();
                mesh_.facets.create_polygon(base_current_facet_.size());
                for(index_t i=0; i<base_current_facet_.size(); ++i) {
                    mesh_.facets.set_vertex(f, i, base_current_facet_[i]);
                }
                mesh_facet_seed_[f] = facet_seed();
                mesh_facet_tet_[f] = facet_tet();
                base_current_facet_.resize(0);
            } else {
                end_facet();
            }
        }
        facet_seed_ = index_t(-1);
        facet_tet_ = index_t(-1);
    }

    void RVDPolyhedronCallback::end_polyhedron_internal() {
        if(use_mesh_) {
            if(simplify_voronoi_facets_ && simplifier_ != nullptr) {
                // The polyhedron is analyzed and buffered.
                simplifier_->add_cell(
                    seed_, simplex_,
                    mesh_, mesh_vertex_sym_,
                    mesh_facet_seed_, mesh_facet_tet_,
                    mesh_vertex_gid_,
                    simplify_boundary_facets_angle_threshold_
                );
                if(!conforming_simplification_) {
                    // Each polyhedron is simplified independently
                    simplifier_->resolve();
                    simplifier_->set_current(0);
                    mesh_.facets.connect();
                    process_polyhedron_mesh();
                    simplifier_->clear();
                }
                // Else it will be processed by flush_deferred_polyhedra().
            } else {
                mesh_.facets.connect();
                process_polyhedron_mesh();
            }
            mesh_.clear(true,true);
            mesh_vertex_gid_.resize(0);
            delete vertex_map_;
            vertex_map_ = nullptr;
        } else {
            end_polyhedron();
        }
        seed_ = index_t(-1);
        simplex_ = index_t(-1);
    }

    /********************************************************************/

    void RVDPolyhedronCallback::process_polyhedron_mesh() {
        if(simplify_voronoi_facets_ && simplifier_ != nullptr) {
            simplifier_->apply_current(
                mesh_, mesh_facet_seed_, mesh_facet_tet_
            );
        }
        if(tessellate_non_convex_facets_) {
            tessellate_non_convex_facets(&mesh_, &mesh_vertex_gid_);
        }
        begin_polyhedron(seed(), tet());
        for(index_t f=0; f<mesh_.facets.nb(); ++f) {
            facet_seed_ = mesh_facet_seed_[f];
            facet_tet_ = mesh_facet_tet_[f];
            begin_facet(facet_seed_, facet_tet_);
            for(index_t lv=0; lv<mesh_.facets.nb_vertices(f); ++lv) {
                index_t v = mesh_.facets.vertex(f,lv);
                vertex(mesh_.vertices.point_ptr(v), mesh_vertex_sym_[v]);
            }
            end_facet();
        }
        end_polyhedron();
    }

    void RVDPolyhedronCallback::flush_deferred_polyhedra() {
        if(simplifier_ == nullptr || simplifier_->nb_cells() == 0) {
            return;
        }
        // Global decision: vertices that are kept, regions that are merged
        simplifier_->resolve();
        for(index_t c = 0; c < simplifier_->nb_cells(); ++c) {
            simplifier_->restore_cell(
                c, mesh_,
                mesh_vertex_sym_, mesh_facet_seed_, mesh_facet_tet_
            );
            mesh_.facets.connect();
            mesh_vertex_gid_ = simplifier_->gid(c);
            seed_ = simplifier_->seed(c);
            simplex_ = simplifier_->simplex(c);
            simplifier_->set_current(c);
            process_polyhedron_mesh();
            mesh_.clear(true,true);
            mesh_vertex_gid_.resize(0);
            simplifier_->release_cell(c);
        }
        seed_ = index_t(-1);
        simplex_ = index_t(-1);
        simplifier_->clear();
    }

    /********************************************************************/

    void RVDPolyhedronCallback::begin() {
        last_seed_ = index_t(-1);
        delete conformity_vertex_map_;
        conformity_vertex_map_ = nullptr;
        mesh_vertex_gid_.resize(0);
        if(simplifier_ != nullptr) {
            simplifier_->clear();
        }
    }

    void RVDPolyhedronCallback::end() {
        if(simplify_internal_tet_facets_ && seed_ != index_t(-1)) {
            end_polyhedron_internal();
        }
        flush_deferred_polyhedra();
    }

    void RVDPolyhedronCallback::operator() (
        index_t v,
        index_t t,
        const GEOGen::ConvexCell& C
    ) const {

        GEO::RVDPolyhedronCallback& callbacks =
            const_cast<GEO::RVDPolyhedronCallback&>(*this);

        if(simplify_internal_tet_facets_) {
            if(v != last_seed_) {
                if(last_seed_ != index_t(-1)) {
                    callbacks.end_polyhedron_internal();
                }
                callbacks.begin_polyhedron_internal(v,t);
            }
        } else {
            callbacks.begin_polyhedron_internal(v,t);
        }

        // Remember that ConvexCell is represented in dual form !
        //   - ConvexCell's vertices are facets
        //   - ConvexCell's triangles are vertices

        for(index_t cv = 0; cv < C.max_v(); ++cv) {
            signed_index_t ct = C.vertex_triangle(cv);
            if(ct == -1) {
                continue;
            }
            geo_debug_assert(C.triangle_is_used(index_t(ct)));

            signed_index_t adjacent = C.vertex_id(cv);
            signed_index_t v_adj = -1;
            signed_index_t t_adj = -1;

            if(adjacent < 0) {
                // Negative adjacent indices correspond to
                // tet-tet links
                t_adj = -adjacent - 1;
            } else if(adjacent > 0) {
                // Positive adjacent indices correspond to
                // Voronoi seed - Voronoi seed link
                v_adj = adjacent - 1;
            } // Zero adjacent indices corresponds to
            // tet facet on border.

            callbacks.begin_facet_internal(index_t(v_adj), index_t(t_adj));

            GEOGen::ConvexCell::Corner first(
                index_t(ct), C.find_triangle_vertex(index_t(ct), cv)
            );

            GEOGen::ConvexCell::Corner c = first;
            do {
                const GEOGen::Vertex& vx = C.triangle_dual(c.t);
                callbacks.vertex_internal(vx.point(), vx.sym());
                C.move_to_next_around_vertex(c);
            } while(c != first);
            callbacks.end_facet_internal();
        }

        if(!simplify_internal_tet_facets_) {
            callbacks.end_polyhedron_internal();
        }
    }

    /********************************************************************/

    BuildRVDMesh::BuildRVDMesh(Mesh& output_mesh) :
        output_mesh_(output_mesh), shrink_(0.0) {
        cell_vertex_map_ = nullptr;
        global_vertex_map_ = nullptr;
        current_cell_id_ = 0;
        generate_ids_ = false;
    }

    BuildRVDMesh::~BuildRVDMesh() {
        if(generate_ids_) {
            cell_id_.unbind();
            seed_id_.unbind();
            vertex_id_.unbind();
            facet_seed_id_.unbind();
            delete global_vertex_map_;
            global_vertex_map_ = nullptr;
        }
        delete cell_vertex_map_;
        cell_vertex_map_ = nullptr;
    }

    void BuildRVDMesh::set_generate_ids(bool x) {
        if(x == generate_ids_) {
            return;
        }
        generate_ids_ = x;
        if(generate_ids_) {
            cell_id_.bind(
                output_mesh_.facets.attributes(), "cell_id"
            );
            seed_id_.bind(
                output_mesh_.facets.attributes(), "seed_id"
            );
            vertex_id_.bind(
                output_mesh_.vertices.attributes(), "vertex_id"
            );
            facet_seed_id_.bind(
                output_mesh_.facets.attributes(), "facet_seed_id"
            );
            global_vertex_map_ = new RVDVertexMap;
        } else {
            cell_id_.unbind();
            seed_id_.unbind();
            vertex_id_.unbind();
            facet_seed_id_.unbind();
            delete global_vertex_map_;
            global_vertex_map_ = nullptr;
        }
    }

    void BuildRVDMesh::set_shrink(double x) {
        shrink_ = x;
        if(shrink_ != 0.0) {
            set_use_mesh(true);
        }
    }

    void BuildRVDMesh::begin() {
        RVDPolyhedronCallback::begin();
        output_mesh_.clear();
        output_mesh_.vertices.set_dimension(3);
    }

    void BuildRVDMesh::end() {
        RVDPolyhedronCallback::end();
        output_mesh_.facets.connect();
    }


    void BuildRVDMesh::begin_polyhedron(index_t seed, index_t tetrahedron) {
        geo_argused(tetrahedron);
        geo_argused(seed);
        delete cell_vertex_map_;
        cell_vertex_map_ = new RVDVertexMap;
        cell_vertex_map_->set_first_vertex_index(
            output_mesh_.vertices.nb()
        );
    }

    void BuildRVDMesh::begin_facet(index_t facet_seed, index_t facet_tet_facet) {
        geo_argused(facet_seed);
        geo_argused(facet_tet_facet);
        current_facet_.resize(0);
    }

    void BuildRVDMesh::vertex(
        const double* geometry, const GEOGen::SymbolicVertex& symb
    ) {
        index_t v = cell_vertex_map_->find_or_create_vertex(seed(), symb);
        if(v >= output_mesh_.vertices.nb()) {
            output_mesh_.vertices.create_vertex(geometry);
            if(generate_ids_) {
                vertex_id_[v] = int(
                    global_vertex_map_->find_or_create_vertex(seed(), symb)
                );
            }
        }
        current_facet_.push_back(v);
    }

    void BuildRVDMesh::end_facet() {
        index_t f = output_mesh_.facets.nb();
        output_mesh_.facets.create_polygon(current_facet_.size());
        for(index_t i=0; i<current_facet_.size(); ++i) {
            output_mesh_.facets.set_vertex(f,i,current_facet_[i]);
        }
        if(generate_ids_) {
            seed_id_[f] = int(seed());
            cell_id_[f] = int(current_cell_id_);
            facet_seed_id_[f] = int(facet_seed());
        }
    }

    void BuildRVDMesh::end_polyhedron() {
        ++current_cell_id_;
    }

    void BuildRVDMesh::process_polyhedron_mesh() {
        if(shrink_ != 0.0 && mesh_.vertices.nb() != 0) {
            vec3 center(0.0, 0.0, 0.0);
            for(index_t v=0; v<mesh_.vertices.nb(); ++v) {
                center += vec3(mesh_.vertices.point_ptr(v));
            }
            center = (1.0 / double(mesh_.vertices.nb())) * center;
            for(index_t v=0; v<mesh_.vertices.nb(); ++v) {
                vec3 p(mesh_.vertices.point_ptr(v));
                p = shrink_ * center + (1.0 - shrink_) * p;
                mesh_.vertices.point_ptr(v)[0] = p.x;
                mesh_.vertices.point_ptr(v)[1] = p.y;
                mesh_.vertices.point_ptr(v)[2] = p.z;
            }
        }
        RVDPolyhedronCallback::process_polyhedron_mesh();
    }

}
